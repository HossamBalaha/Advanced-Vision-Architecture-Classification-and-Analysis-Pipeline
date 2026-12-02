import argparse
from pathlib import Path

import numpy
import pandas as pd
import torch
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
from HMB.PyTorchHelper import LoadModel, EvaluateModelOnPerturbations
from HMB.Utils import fprint, ReadProjectConfig
from PIL import Image
from torchvision import transforms

from Phase1_PyTorchPretrainedViTPipeline import PyTorchFolderBasedDataPipeline


# Define the function to create a prediction callable for the HMB evaluator.
def CreatePredictionCallable(model, device, imageSize):
  # Define the image transformation pipeline.
  transformPipeline = transforms.Compose([
    # Resize the image to the target size.
    transforms.Resize((imageSize, imageSize)),
    # Convert the image to a tensor.
    transforms.ToTensor()
  ])

  # Define the prediction function that accepts an image and optional extra arguments.
  def PredictFn(*args):
    # Extract the image argument from the first positional argument.
    imageInput = args[0]

    # Convert the input to a PIL Image regardless of the original type.
    if (isinstance(imageInput, torch.Tensor)):
      # Squeeze batch dimension if present and convert to PIL.
      tensorInput = imageInput.squeeze(0) if (imageInput.dim() == 4) else imageInput
      # Convert the tensor to a PIL Image.
      pilImage = transforms.ToPILImage()(tensorInput.cpu())
    elif (isinstance(imageInput, numpy.ndarray)):
      # Check if the numpy array is in CHW format and convert to HWC.
      if (imageInput.ndim == 3 and imageInput.shape[0] <= 4):
        # Transpose from CHW to HWC format.
        imageInput = numpy.transpose(imageInput, (1, 2, 0))
      # Check if the array is float and scale to uint8.
      if (imageInput.dtype == numpy.float32 or imageInput.dtype == numpy.float64):
        # Scale float values to the 0-255 range.
        imageInput = (imageInput * 255.0).clip(0, 255).astype(numpy.uint8)
      # Check if the image has an alpha channel and remove it.
      if (imageInput.ndim == 3 and imageInput.shape[2] == 4):
        # Drop the alpha channel to keep only RGB.
        imageInput = imageInput[:, :, :3]
      # Check if the image is grayscale and convert to RGB.
      if (imageInput.ndim == 2):
        # Stack grayscale into three channels.
        imageInput = numpy.stack([imageInput, imageInput, imageInput], axis=-1)
      # Convert the numpy array to a PIL Image.
      pilImage = Image.fromarray(imageInput)
    elif (isinstance(imageInput, Image.Image)):
      # Use the PIL Image directly.
      pilImage = imageInput
    else:
      # Raise an error for unsupported input types.
      raise TypeError("Unsupported input type: " + str(type(imageInput)))

    # Ensure the PIL Image is in RGB mode.
    if (pilImage.mode != "RGB"):
      # Convert to RGB mode.
      pilImage = pilImage.convert("RGB")

    # Apply the transformation pipeline and add a batch dimension.
    inputTensor = transformPipeline(pilImage).unsqueeze(0).to(device)

    # Disable gradient computation for inference.
    with torch.no_grad():
      # Perform the forward pass through the model.
      outputs = model(inputTensor)
      # Check if the output is a tuple and extract the logits.
      if (isinstance(outputs, tuple)):
        # Extract the first element as logits.
        outputs = outputs[0]
      # Apply softmax to get probabilities and move to CPU.
      probabilities = torch.softmax(outputs, dim=1).cpu().numpy()

    # Return the 1D array of class probabilities for the first sample.
    return probabilities[0]

  # Return the prediction function.
  return PredictFn


# Define the function to run robustness analysis.
def RunRobustnessAnalysis(model, datasetDirectory, outputDirectory, imageSize, classNames, device):
  # Convert the output directory to a Path object.
  outputPath = Path(outputDirectory)
  # Create the output directory if it does not exist.
  outputPath.mkdir(parents=True, exist_ok=True)
  # Define the list of perturbations to evaluate.
  perturbationsList = ["gaussian", "brightness", "jpeg", "speckle", "contrast"]
  # Define the severity levels for each perturbation.
  severityLevels = [0.1, 0.2, 0.3, 0.4, 0.5]
  # Print the starting message.
  print("Starting robustness and perturbation analysis.")
  # Create the prediction callable for the HMB evaluator.
  predictFn = CreatePredictionCallable(model, device, imageSize)
  # Call the HMB helper to evaluate the model on perturbations.
  robustnessResults = EvaluateModelOnPerturbations(
    model=predictFn,
    run="RobustnessRun",
    datasetDir=datasetDirectory,
    storeDir=str(outputPath),
    perturbations=perturbationsList,
    levels=severityLevels,
    maxSamples=200,
    preprocessFn=None,
    subset="test",
    eps=1e-10,
    dpi=720,
  )
  # Print the completion message.
  print("Robustness analysis complete. Results saved to " + str(outputPath))
  # Return the results' dictionary.
  return robustnessResults


if (__name__ == "__main__"):
  fprint("Starting the robustness and perturbation analysis script.")
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Robustness and Perturbation Analysis")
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

  # Extract the split name from the configuration.
  splitName = config.get("TargetSplit", "test")
  fprint(f"Using split \"{splitName}\".")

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

  # Define the output directory for the results based on the best model's experiment and run names.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx[
    "RunName"] / "Robustness"
  modelName = bestRecordIdx["ExperimentName"].split("-")[1]
  fprint(f"Detected model name: {modelName}.")

  # Determine effective image size based on model.
  imageSize = int(config.get("ImageSize", 224))
  effectiveImageSize = imageSize
  if (modelName == "SwinTransformerV2" or modelName == "SwinV2"):
    effectiveImageSize = 256
    fprint(f"Detected SwinTransformerV2. Overriding image size to {effectiveImageSize}.")

  # Create the data pipeline to get class names.
  pipeline = PyTorchFolderBasedDataPipeline(dataDir=datasetPath, imageSize=effectiveImageSize)
  # Build the model.
  model, _ = BuildViTModel(modelName, len(pipeline.classNames), device, effectiveImageSize)
  # Load the model weights.
  model = LoadModel(model, modelCheckpointPath, device)
  # Set the model to evaluation mode.
  model.eval()
  # Move the model to the device.
  model = model.to(device)
  # Run the robustness analysis.
  RunRobustnessAnalysis(model, datasetPath, outputDirectory, effectiveImageSize, pipeline.classNames, device)
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  pipeline.Shutdown()
