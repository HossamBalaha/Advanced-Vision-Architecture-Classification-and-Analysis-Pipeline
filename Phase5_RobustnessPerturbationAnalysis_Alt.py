# ==============================================================================
# PHASE 5 (ALTERNATIVE) - ROBUSTNESS AND PERTURBATION ANALYSIS.
# ==============================================================================
# This is the alternative implementation of Phase5_RobustnessPerturbationAnalysis.
# It keeps the exact HMB evaluation engine (EvaluateModelOnPerturbations) and the
# exact model-resolution logic of the original phase, and adds:
#   1. A configuration-driven evaluation grid: the perturbation families, the
#      severity levels, the maximum number of samples, the evaluated split, and
#      the figure resolution are read from the optional "Robustness" section of
#      config.pytorch.yaml (every key defaults to the exact previous behavior,
#      so the section can be omitted entirely).
#   2. A persisted run-configuration echo (RobustnessRunConfig.json) and the
#      returned results dictionary (RobustnessResults.json) next to the HMB
#      artifacts, so the robustness runs stay fully reproducible and auditable.
# Merge it into the original phase whenever the additions are wanted.

import argparse
import json
from pathlib import Path

import numpy
import pandas as pd
import torch
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
from HMB.PyTorchHelper import LoadModel, EvaluateModelOnPerturbations
from HMB.Utils import fprint, NumpyEncoder, ReadProjectConfig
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


# Define the function to persist the robustness run configuration echo.
def WriteRobustnessRunConfig(outputPath, runConfig):
  # Persist the resolved run configuration as a JSON artifact.
  with open(Path(outputPath) / "RobustnessRunConfig.json", "w") as jsonFile:
    # Dump the run configuration with indentation and the NumPy-aware encoder.
    jsonFile.write(json.dumps(runConfig, indent=4, cls=NumpyEncoder))
  # Print the persistence confirmation.
  fprint("Robustness run configuration saved to " + str(Path(outputPath) / "RobustnessRunConfig.json"))


# Define the function to persist the returned robustness results dictionary.
def WriteRobustnessResults(outputPath, robustnessResults):
  # Guard the persistence against non-serializable HMB return payloads.
  try:
    # Persist the returned robustness results as a JSON artifact.
    with open(Path(outputPath) / "RobustnessResults.json", "w") as jsonFile:
      # Dump the results dictionary with indentation and the NumPy-aware encoder.
      jsonFile.write(json.dumps(robustnessResults, indent=4, cls=NumpyEncoder))
    # Print the persistence confirmation.
    fprint("Robustness results dictionary saved to " + str(Path(outputPath) / "RobustnessResults.json"))
  except (TypeError, ValueError):
    # Fall back to a plain text representation for exotic payloads.
    with open(Path(outputPath) / "RobustnessResults.txt", "w") as textFile:
      # Write the raw string representation of the results.
      textFile.write(str(robustnessResults))
    # Print the fallback persistence confirmation.
    fprint("Robustness results dictionary saved to " + str(Path(outputPath) / "RobustnessResults.txt"))


# Define the function to print a defensive summary of the robustness results.
def PrintRobustnessSummary(robustnessResults):
  # Check whether the HMB helper returned a dictionary summary.
  if (isinstance(robustnessResults, dict)):
    # Print the summary banner.
    fprint("Robustness summary keys: " + ", ".join(str(key) for key in robustnessResults.keys()))
    # Iterate over the top-level entries of the results dictionary.
    for (key, value) in robustnessResults.items():
      # Print only scalar entries to keep the console summary readable.
      if (isinstance(value, (int, float, str, bool)) or (value is None)):
        # Print the scalar summary line.
        fprint("  " + str(key) + ": " + str(value))
  else:
    # Print the plain type of the returned payload when it is not a dictionary.
    fprint("Robustness results returned as: " + type(robustnessResults).__name__)


# Define the function to run robustness analysis.
def RunRobustnessAnalysis(model, datasetDirectory, outputDirectory, imageSize, classNames, device,
                          perturbationsList=None, severityLevels=None, maxSamples=200, subsetName="test",
                          figureDpi=720):
  # Resolve the perturbation families with the previous default behavior.
  perturbationsList = list(perturbationsList) if (perturbationsList) else ["gaussian", "brightness", "jpeg",
                                                                           "speckle", "contrast"]
  # Resolve the severity levels with the previous default behavior.
  severityLevels = list(severityLevels) if (severityLevels) else [0.1, 0.2, 0.3, 0.4, 0.5]
  # Convert the output directory to a Path object.
  outputPath = Path(outputDirectory)
  # Create the output directory if it does not exist.
  outputPath.mkdir(parents=True, exist_ok=True)
  # Print the starting message.
  fprint("Starting robustness and perturbation analysis.")
  # Print the resolved evaluation grid for full run provenance.
  fprint("Robustness grid: {} perturbation(s) x {} severity level(s) (max {} samples, split \"{}\", dpi {}).".format(
    len(perturbationsList), len(severityLevels), maxSamples, subsetName, figureDpi))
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
    maxSamples=maxSamples,
    preprocessFn=None,
    subset=subsetName,
    eps=1e-10,
    dpi=figureDpi,
  )
  # Persist the resolved run configuration next to the HMB artifacts.
  WriteRobustnessRunConfig(outputPath, {
    "Perturbations" : perturbationsList,
    "SeverityLevels": severityLevels,
    "MaxSamples"    : maxSamples,
    "Subset"        : subsetName,
    "Dpi"           : figureDpi,
    "ImageSize"     : imageSize,
  })
  # Persist the returned robustness results dictionary next to the HMB artifacts.
  WriteRobustnessResults(outputPath, robustnessResults)
  # Print the defensive console summary of the returned results.
  PrintRobustnessSummary(robustnessResults)
  # Print the completion message.
  fprint("Robustness analysis complete. Results saved to " + str(outputPath))
  # Return the results' dictionary.
  return robustnessResults


if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the robustness and perturbation analysis script.")
  # Ignore warnings and update the matplotlib settings for headless rendering.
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

  # Resolve the optional Robustness section of the configuration.
  robustnessConfig = config.get("Robustness", {})
  # Resolve the perturbation families (defaulting to the previous behavior).
  perturbationsList = [str(name) for name in robustnessConfig.get(
    "Perturbations", ["gaussian", "brightness", "jpeg", "speckle", "contrast"])]
  # Resolve the severity levels (defaulting to the previous behavior).
  severityLevels = [float(level) for level in robustnessConfig.get(
    "SeverityLevels", [0.1, 0.2, 0.3, 0.4, 0.5])]
  # Resolve the maximum number of evaluated samples per perturbation.
  maxSamples = int(robustnessConfig.get("MaxSamples", 200))
  # Resolve the evaluated split (defaulting to the TargetSplit key, then "test").
  subsetName = str(robustnessConfig.get("Subset", config.get("TargetSplit", "test")))
  # Resolve the figure resolution of the robustness figures.
  figureDpi = int(robustnessConfig.get("Dpi", 720))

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
    # Use the specific checkpoint and resolve the experiment/run names from its path.
    modelCheckpointPath = specificCheckpointPath
    # Resolve the run folder holding the specific checkpoint.
    checkpointRunFolder = Path(modelCheckpointPath).parent
    # Resolve the experiment folder name holding the run folder.
    bestExperimentName = checkpointRunFolder.parent.name
    # Resolve the run folder name of the specific checkpoint.
    bestRunName = checkpointRunFolder.name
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
    # Resolve the best experiment name from the best record.
    bestExperimentName = bestRecordIdx["ExperimentName"]
    # Resolve the best run name from the best record.
    bestRunName = bestRecordIdx["RunName"]
    # Compose the best model checkpoint path from the resolved names.
    modelCheckpointPath = Path(baseOutputDir) / bestExperimentName / bestRunName / "FinalModel.pt"
    if (not Path(modelCheckpointPath).exists()):
      raise FileNotFoundError(f"Best model checkpoint not found at {modelCheckpointPath}. Please check the path.")
  fprint(f"Using model checkpoint: {modelCheckpointPath}.")

  # Define the output directory for the results based on the best model's experiment and run names.
  outputDirectory = Path(baseOutputDir) / bestExperimentName / bestRunName / "Robustness"
  # Resolve the model name from the experiment folder name.
  modelName = bestExperimentName.split("-")[1]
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
  # Run the robustness analysis with the configuration-driven evaluation grid.
  RunRobustnessAnalysis(
    model,
    datasetPath,
    outputDirectory,
    effectiveImageSize,
    pipeline.classNames,
    device,
    perturbationsList=perturbationsList,
    severityLevels=severityLevels,
    maxSamples=maxSamples,
    subsetName=subsetName,
    figureDpi=figureDpi,
  )
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  pipeline.Shutdown()
