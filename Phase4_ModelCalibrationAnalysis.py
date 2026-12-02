import argparse
from pathlib import Path

import numpy
import pandas as pd
import torch
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
from HMB.PerformanceMetrics import ComputeECEPlotReliability
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
from HMB.PyTorchHelper import LoadModel
from HMB.Utils import fprint, ReadProjectConfig

from Phase1_PyTorchPretrainedViTPipeline import PyTorchFolderBasedDataPipeline


# Define the function to run calibration analysis on a dataset.
def RunCalibrationAnalysis(model, dataLoader, device, outputDirectory):
  # Initialize the list for all confidences.
  allConfidences = []
  # Initialize the list for all predictions.
  allPredictions = []
  # Initialize the list for all true labels.
  allLabels = []
  # Set the model to evaluation mode.
  model.eval()
  # Disable gradient computation.
  with torch.no_grad():
    # Iterate over the data loader.
    for inputs, labels in dataLoader:
      # Move inputs to the specified device.
      inputs = inputs.to(device)
      # Move labels to the specified device.
      labels = labels.to(device)
      # Perform the forward pass.
      outputs = model(inputs)
      # Apply softmax to get probabilities.
      probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
      # Get the maximum probabilities.
      maxProbabilities = numpy.max(probabilities, axis=1)
      # Get the predicted classes.
      predictedClasses = numpy.argmax(probabilities, axis=1)
      # Extend the confidences list.
      allConfidences.extend(maxProbabilities)
      # Extend the predictions list.
      allPredictions.extend(predictedClasses)
      # Extend the true labels list.
      allLabels.extend(labels.cpu().numpy())
  # Convert the confidences list to a numpy array.
  allConfidences = numpy.array(allConfidences)
  # Convert the predictions list to a numpy array.
  allPredictions = numpy.array(allPredictions)
  # Convert the true labels list to a numpy array.
  allLabels = numpy.array(allLabels)
  # Convert the output directory to a Path object.
  outputPath = Path(outputDirectory)
  # Create the output directory if it does not exist.
  outputPath.mkdir(parents=True, exist_ok=True)
  # Compute the ECE and plot the reliability diagram using the HMB helper.
  ece, binAccs, binConfs, binCounts = ComputeECEPlotReliability(
    confidences=allConfidences,
    predictions=allPredictions,
    labels=allLabels,
    nBins=10,
    title="Reliability Diagram",
    save=True,
    fileName=str(outputPath / "ReliabilityDiagram.pdf"),
    display=False,
    dpi=720
  )
  # Print the ECE value.
  print(f"Expected Calibration Error: {ece:.4f}")
  # Print the completion message.
  print(f"Calibration analysis complete. Results saved to {outputPath}")


if (__name__ == "__main__"):
  fprint("Starting the calibration analysis.")
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Calibration Analysis on Dataset")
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
    "RunName"] / "Calibration"
  modelName = bestRecordIdx["ExperimentName"].split("-")[1]
  fprint(f"Detected model name: {modelName}.")

  # Determine effective image size based on model.
  imageSize = int(config.get("ImageSize", 224))
  effectiveImageSize = imageSize
  if (modelName == "SwinTransformerV2" or modelName == "SwinV2"):
    effectiveImageSize = 256
    fprint(f"Detected SwinTransformerV2. Overriding image size to {effectiveImageSize}.")

  # Create the data pipeline.
  pipeline = PyTorchFolderBasedDataPipeline(dataDir=datasetPath, imageSize=effectiveImageSize)
  # Build the model.
  model, _ = BuildViTModel(modelName, len(pipeline.classNames), device, effectiveImageSize)
  # Load the model weights.
  model = LoadModel(model, modelCheckpointPath, device)
  # Move the model to the device.
  model = model.to(device)
  # Run the calibration analysis.
  RunCalibrationAnalysis(model, pipeline.test, device, outputDirectory)
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  pipeline.Shutdown()
