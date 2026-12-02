import argparse
from pathlib import Path

import pandas as pd
import torch
from HMB.ExplainabilityHelper import CAMExplainerPyTorch
from HMB.Initializations import IMAGE_SUFFIXES, UpdateMatplotlibSettings, IgnoreWarnings
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
from HMB.PyTorchHelper import LoadModel
from HMB.Utils import fprint, ReadProjectConfig


# Define the function to run PyTorch CAM explainability on a dataset split using a timm model.
def RunTimmCamExplainabilityOnDataset(
    timmModel,
    datasetPath,
    splitName,
    outputDirectory,
    classNames,
    imageSize=224,
    maxImagesPerClass=25,
):
  # Define the list of available CAM techniques from the HMB package.
  availableCamMethods = [
    "gradcam",
    "gradcampp",
    "xgradcam",
    "eigencam",
    "layercam",
    "scorecam",
    "ablationcam",
    "saliency",
    "smoothgrad",
    "integratedgradients",
    "occlusion",
    "gradxinput",
    "smoothgradcampp",
    "rise",
    "featureablation",
    "vitgradcam",
    "vitxgradcam",
    "viteigencam",
  ]

  # Convert the dataset path to a Path object.
  datasetPathObj = Path(datasetPath)

  splitPath = datasetPathObj / splitName
  if (not splitPath.exists()):
    # Raise an error if the specified split directory does not exist.
    raise FileNotFoundError(f"Split directory \"{splitPath}\" does not exist.")

  files = {
    classIdx: list((splitPath / className).rglob("*"))
    for classIdx, className in classNames.items()
  }

  # Create a list to hold the selected image files for explainability.
  imageFiles = []
  for classIdx, fileList in files.items():
    # Filter the file list to include only valid image files based on their extensions.
    validFiles = [f for f in fileList if f.suffix.lower() in IMAGE_SUFFIXES]
    # Limit the number of images per class to the specified maximum.
    limitedFiles = validFiles[:maxImagesPerClass]
    # Extend the main image files list with the selected files for this class.
    imageFiles.extend(limitedFiles)

  # Determine the computation device based on CUDA availability.
  if (torch.cuda.is_available()):
    # Set the device to CUDA.
    deviceName = "cuda"
  else:
    # Set the device to CPU.
    deviceName = "cpu"

  # Iterate through each CAM technique to apply explainability.
  for camMethod in availableCamMethods:
    # Initialize the PyTorch CAM explainer with the current method.
    explainer = CAMExplainerPyTorch(
      torchModel=timmModel,
      device=deviceName,
      camType=camMethod,
      imgSize=imageSize,
      outputBase=outputDirectory,
      alpha=0.45,
      debug=False,
      figsize=(16, 14),
      addFooter=False,
    )

    # Process the directory of images using the initialized explainer.
    results = explainer.ProcessDirectory(
      imageFiles=imageFiles,
      classNames=classNames,
    )

    # Print the result summary for the current CAM technique.
    fprint(f"Completed {camMethod} for timm model on {len(results)} images.")


# Define the main execution block.
if (__name__ == "__main__"):
  # Print the starting message.
  fprint("Starting ViT XAI Pipeline...")
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT XAI on Dataset")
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
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx["RunName"] / "XAI_Results"
  fprint(f"Output directory for XAI results: {outputDirectory}.")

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

  # Run the PyTorch CAM explainability pipeline on the dataset using the timm model.
  fprint("Running PyTorch CAM explainability pipeline...")
  RunTimmCamExplainabilityOnDataset(
    timmModel=model,
    datasetPath=datasetPath,
    splitName=splitName,
    outputDirectory=outputDirectory,
    classNames=classNamesMapping,
    imageSize=effectiveImageSize,
    maxImagesPerClass=maxImagesPerClass,
  )
