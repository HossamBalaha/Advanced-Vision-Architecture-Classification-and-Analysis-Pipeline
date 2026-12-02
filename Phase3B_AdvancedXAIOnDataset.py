import argparse
import traceback
from pathlib import Path
from typing import Dict, List

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
import torch
from HMB.ExplainabilityHelper import CAMExplainerPyTorch
from HMB.Initializations import IMAGE_SUFFIXES, UpdateMatplotlibSettings, IgnoreWarnings
from HMB.PyTorchHelper import LoadModel
from HMB.Utils import fprint, ReadProjectConfig
from PIL import Image
from mpl_toolkits.axes_grid1 import make_axes_locatable
from torchvision import transforms

from Phase1_PyTorchPretrainedViTPipeline import BuildViTModel


def RunAdvancedXaiOnDataset(
    model: torch.nn.Module,
    datasetPath: str,
    splitName: str,
    outputDirectory: str,
    classNames: Dict[int, str],
    imageSize: int = 224,
    maxImagesPerClass=25,
    methods: List[str] = [
      "integratedgradients",
      "smoothgrad",
      "rise",
      "featureablation",
      "vitgradcam",
      "vitxgradcam",
      "viteigencam",
    ]
) -> None:
  '''
  Runs advanced XAI methods on a dataset split and generates a combined figure.
  '''

  # Convert the dataset path to a Path object.
  datasetPathObj = Path(datasetPath)
  # Construct the split path.
  splitPath = datasetPathObj / splitName

  # Check if the split path does not exist.
  if (not splitPath.exists()):
    # Raise a FileNotFoundError.
    raise FileNotFoundError(f"Split directory \"{splitPath}\" does not exist.")

  # Initialize the files' dictionary.
  files = {
    classKey: list((splitPath / className).rglob("*"))
    for classKey, className in classNames.items()
  }
  # Initialize the list for image files and their corresponding classes.
  imageFiles = []
  imageClasses = []

  # Iterate over the files' dictionary.
  for classKey, fileList in files.items():
    # Filter valid image files.
    validFiles = [
      fileObj for fileObj in fileList
      if fileObj.suffix.lower() in IMAGE_SUFFIXES
    ]
    # Limit the number of files per class.
    limitedFiles = validFiles[:maxImagesPerClass]
    # Extend the image files list.
    imageFiles.extend(limitedFiles)
    # Extend the image classes list.
    imageClasses.extend([classKey] * len(limitedFiles))

  fprint(f"Total images to process: {len(imageFiles)} from split \"{splitName}\".")
  fprint(f"Output directory for XAI results: {outputDirectory}.")
  fprint(f"Using the following XAI methods: {methods}.")
  for imgPath in imageFiles:
    fprint(
      f"Image: {imgPath} | "
      f"Class: {classNames.get(imageClasses[imageFiles.index(imgPath)], 'Unknown')}"
    )

  # Determine the device to use.
  deviceName = "cuda" if torch.cuda.is_available() else "cpu"
  # Print the device being used.
  fprint(f"Using device: {deviceName}")
  # Print the processing message.
  fprint(f"Processing {len(imageFiles)} images with {len(methods)} XAI methods...")

  # Convert the output directory to a Path object.
  outputDir = Path(outputDirectory)
  # Create the output directory if it does not exist.
  outputDir.mkdir(parents=True, exist_ok=True)

  # Define the image transformation pipeline.
  transform = transforms.Compose([
    transforms.Resize((imageSize, imageSize)),
    transforms.ToTensor()
  ])

  # Iterate over each image path.
  for imgPath in imageFiles:
    try:
      # Load the image and convert to RGB.
      img = Image.open(imgPath).convert("RGB")
      # Apply the transformation and add a batch dimension.
      imgTensor = transform(img).unsqueeze(0).to(deviceName)
      # Convert the processed tensor back to a PIL image to ensure exact pixel match with the model input.
      imgDisplay = transforms.ToPILImage()(imgTensor.squeeze(0).cpu())

      # Set the model to evaluation mode.
      model.eval()
      # Disable gradient calculation for prediction.
      with torch.no_grad():
        # Get model outputs.
        outputs = model(imgTensor)
        # Determine the predicted class.
        predClass = outputs.argmax(dim=1).item()
        # Compute the predicted probability.
        predProb = torch.softmax(outputs, dim=1)[0, predClass].item()

      # Get the true class name from the mapping.
      trueClassName = classNames.get(imageClasses[imageFiles.index(imgPath)], "Unknown")

      # Print the processing status.
      fprint(f"Processing: {imgPath.name} | True: {trueClassName} | Pred: {predClass} ({predProb:.2f})")

      # Initialize the results' dictionary.
      results = {}

      # Iterate through each CAM technique to apply explainability.
      for camMethod in methods:
        # Initialize the PyTorch CAM explainer with the current method.
        explainer = CAMExplainerPyTorch(
          torchModel=model,
          device=deviceName,
          camType=camMethod,
          imgSize=imageSize,
          debug=False,
        )
        # Compute the saliency map.
        mask = explainer.ComputeSaliency(imgTensor, predClass)
        # Format the method name using the explainer helper.
        formattedName = explainer.CamTypeToFolderName(camMethod)
        # Store the mask in the results' dictionary.
        results[formattedName] = mask
        fprint("Mask shape: ", mask.shape, " | Min: ", mask.min(), " | Max: ", mask.max())

      # Create a new figure for visualization.
      fig = plt.figure(figsize=(20, 5), constrained_layout=False)
      # Calculate the number of columns for the grid.
      numCols = len(results) + 1
      # Create a GridSpec for the figure.
      gs = gridspec.GridSpec(1, numCols, figure=fig, wspace=0.1)

      # Add the original image subplot.
      axOrig = fig.add_subplot(gs[0, 0])
      # Display the resized original image.
      axOrig.imshow(imgDisplay, extent=[0, imageSize, imageSize, 0])
      # Set the title for the original image.
      predClassName = classNames.get(predClass, "Unknown")
      axOrig.set_title(
        f"Original Cls: {trueClassName}\nPred: {predClassName} "
        f"({predProb:.2f})", fontsize=12, fontweight="bold"
      )
      # Turn off the axis for the original image.
      axOrig.axis("off")
      fprint("Original image shape: ", imgDisplay.size)

      # Iterate over the results to plot XAI masks.
      for idx, (methodName, mask) in enumerate(results.items()):
        # Squeeze the mask to remove singleton dimensions for matplotlib.
        mask = mask.squeeze()
        # Convert mask to numpy array if it is a tensor.
        if (isinstance(mask, torch.Tensor)):
          # Move the tensor to CPU and convert to numpy.
          mask = mask.cpu().numpy()
        # Add a subplot for the current method.
        ax = fig.add_subplot(gs[0, idx + 1])
        # Display the resized original image as background with explicit extent for perfect alignment.
        ax.imshow(imgDisplay, extent=[0, imageSize, imageSize, 0])
        # Overlay the mask on the original image with explicit extent to ensure perfect alignment.
        im = ax.imshow(
          mask, cmap="jet", alpha=0.5, interpolation="bicubic",
          extent=[0, imageSize, imageSize, 0], rasterized=True
        )
        # Set the title for the current method.
        ax.set_title(f"{methodName}", fontsize=12, fontweight="bold")
        # Create a divider for the axes to add a colorbar without shrinking the image.
        divider = make_axes_locatable(ax)
        # Append a new axes to the right of the main axes for the colorbar.
        cax = divider.append_axes("right", size="5%", pad=0.05)
        # Add a colorbar for the mask in the new axes.
        cbar = plt.colorbar(im, cax=cax)
        # Set the y-ticks of the colorbar to be empty.
        cbar.ax.set_yticks([])
        # Turn off the axis for the current method.
        ax.axis("off")

      # Adjust the layout of the figure manually to avoid tight_layout warnings with colorbars.
      # fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95, wspace=0.1, hspace=0.1)

      # Construct the save path for the figure and save it as PNG.
      # plt.savefig(outputDir / f"XAI_{imgPath.stem}.png", dpi=720, bbox_inches="tight")
      plt.savefig(outputDir / f"XAI_{imgPath.stem}.png", dpi=720)
      # Save the figure to the specified path as PDF.
      # plt.savefig(outputDir / f"XAI_{imgPath.stem}.pdf", dpi=720, bbox_inches="tight")
      plt.savefig(outputDir / f"XAI_{imgPath.stem}.pdf", dpi=720)
      # Close the figure to free memory.
      plt.close(fig)

    except Exception as e:
      # Print the error message.
      fprint(f"Error processing {imgPath}: {e}")
      # Print the traceback.
      traceback.print_exc()
      # Continue to the next image.
      continue

  # Print the final completion message.
  fprint(f"Advanced XAI processing completed. Results saved to: {outputDir}")


if (__name__ == "__main__"):
  # Print the starting message.
  fprint("Starting Advanced ViT XAI Pipeline...")
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="Advanced ViT XAI on Dataset")
  # Add the command-line argument for the configuration file.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the YAML or JSON configuration file"
  )
  # Parse the command-line arguments into a namespace object.
  args = parser.parse_args()
  # Load the configuration from the file.
  config = ReadProjectConfig(args.config)

  # Extract base parameters for the experiment grid.
  baseOutputDir = str(Path(config.get("OutputDir", "Results")).parent)
  fprint("Getting the results from:", baseOutputDir)

  # Extract the data dir from the configs.
  datasetPath = config.get("DataDir", "./data")
  fprint("Dataset path:", datasetPath)

  devicePref = config.get("Device", "auto")
  # Determine the computation device.
  if (devicePref == "auto"):
    # Use CUDA if available, otherwise CPU.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the specified device.
    device = devicePref
  fprint(f"Using device: {device}.")

  # Extract the maximum number of images per class for explainability from the configuration.
  maxImagesPerClass = int(config.get("MaxImagesPerClass", 25))
  fprint(f"Max images per class for explainability: {maxImagesPerClass}.")

  # Extract the split name for explainability from the configuration.
  splitName = config.get("TargetSplit", "test")
  fprint(f"Using split \"{splitName}\" for explainability.")

  # Find the best model checkpoint path from the configuration or use a specific checkpoint if provided.
  specificCheckpointPath = config.get("SpecificCheckpointPath", None)
  if (specificCheckpointPath is not None):
    modelCheckpointPath = specificCheckpointPath
  else:
    # If no specific checkpoint is provided, use the best checkpoint from the RawResults csv file.
    csvRawPath = Path(baseOutputDir) / "RawResults.csv"
    if (not csvRawPath.exists()):
      raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Cannot determine best model checkpoint.")
    records = pd.read_csv(csvRawPath)
    # Filter records for the specified split and find the best model based on validation accuracy.
    splitRecords = records[records["SplitName"] == splitName.lower().capitalize()]
    if (splitRecords.empty):
      raise ValueError(f"No records found for split \"{splitName}\" in `RawResults.csv`.")
    bestRecordIdx = splitRecords.loc[splitRecords["Weighted Accuracy"].idxmax()]
    modelCheckpointPath = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx[
      "RunName"] / "FinalModel.pt"
    if (not Path(modelCheckpointPath).exists()):
      raise FileNotFoundError(f"Best model checkpoint not found at {modelCheckpointPath}. Please check the path.")
  fprint(f"Using model checkpoint: {modelCheckpointPath}.")

  # Define the output directory for the explainability results based on the best model's experiment and run names.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx[
    "RunName"] / "XAI_Results_Advanced"
  modelName = bestRecordIdx["ExperimentName"].split("-")[1]
  fprint(f"Detected model name: {modelName}.")

  # Determine effective image size based on model.
  imageSize = int(config.get("ImageSize", 224))
  effectiveImageSize = imageSize
  if (modelName == "SwinTransformerV2" or modelName == "SwinV2"):
    effectiveImageSize = 256
    fprint(f"Detected SwinTransformerV2. Overriding image size to {effectiveImageSize}.")

  # Define the class names mapping for the annotations using integer keys and CamelCase values.
  # Determine the target train directory.
  targetDir = Path(datasetPath) / "train"
  # Get sorted list of class directories.
  classDirs = sorted([d for d in targetDir.iterdir() if (d.is_dir())])
  # Create the class names mapping.
  classNamesMapping = {i: d.name for i, d in enumerate(classDirs)}
  numClasses = len(classNamesMapping)
  fprint(f"Class names mapping: {classNamesMapping}.")

  # Build the ViT model with the specified image size.
  # secondaryModel is used for models like CLIP that require a separate visual encoder.
  model, secondaryModel = BuildViTModel(modelName, numClasses, device, effectiveImageSize)
  # Move the model to the specified device.
  model = model.to(device)
  # Load the best model weights from the checkpoint.
  # model.load_state_dict(torch.load(modelCheckpointPath, weights_only=False))
  # Load the best model from the checkpoint for evaluation.
  trainedModel = LoadModel(model, filename=modelCheckpointPath, device=device)

  # Set the model to evaluation mode.
  model.eval()

  if (not outputDirectory.exists()):
    # Create the output directory if it does not exist.
    outputDirectory.mkdir(parents=True, exist_ok=True)
    fprint(f"Created output directory: {outputDirectory}.")

  # Run the advanced XAI on the dataset.
  RunAdvancedXaiOnDataset(
    model=model,
    datasetPath=datasetPath,
    splitName="test",
    outputDirectory=str(outputDirectory),
    classNames=classNamesMapping,
    imageSize=effectiveImageSize,
    maxImagesPerClass=maxImagesPerClass,
    methods=[
      # "integratedgradients",
      # "smoothgrad",
      # "rise",
      # "featureablation",
      "vitgradcam",
      # "vitxgradcam",
      "viteigencam",
      "scorecam",
      "eigencam",
      "xgradcam",
      # "gradcam",
      # "gradcampp",
      # "layercam",
      # "ablationcam",
      # "saliency",
      # "occlusion",
      # "gradxinput",
      # "smoothgradcampp",
    ]
  )
