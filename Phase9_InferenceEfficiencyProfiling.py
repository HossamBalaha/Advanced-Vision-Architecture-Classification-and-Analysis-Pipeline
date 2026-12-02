import argparse
from pathlib import Path

import pandas
import pandas as pd
import torch
from HMB.Examples.ModelsInferenceEfficiencyProfiling import ProfileModelEfficiency
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
from HMB.PlotsHelper import EfficiencyPlotter
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
from HMB.PyTorchModelMemoryProfiler import PyTorchModelMemoryProfiler
from HMB.Utils import ReadProjectConfig
from HMB.Utils import fprint

from Phase1_PyTorchPretrainedViTPipeline import PyTorchFolderBasedDataPipeline

if (__name__ == "__main__"):
  fprint("Starting the inference efficiency profiling script.")
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Inference Efficiency Profiling")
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

  # If no specific checkpoint is provided, use the best checkpoint from the RawResults csv file.
  csvRawPath = Path(baseOutputDir) / "RawResults.csv"
  if (not csvRawPath.exists()):
    raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Cannot determine best model checkpoint.")
  records = pd.read_csv(csvRawPath)

  modelNames = records["ModelName"].unique().tolist()
  fprint("Found the following models in RawResults.csv:", modelNames)

  # Find the best metric values for the specified metric across all models.
  targetMetric = config.get("StatMetric", "Weighted F1")

  if (targetMetric not in records.columns):
    raise ValueError(f"Target metric '{targetMetric}' not found in RawResults.csv columns: {records.columns.tolist()}")

  modelMetrics = {}
  for modelName in modelNames:
    modelRecords = records[records["ModelName"] == modelName]
    bestRecordIdx = modelRecords[targetMetric].idxmax()
    bestRecord = modelRecords.loc[bestRecordIdx]
    if (modelName.strip() == "Fast"):
      modelMetrics["FastViT"] = bestRecord.to_dict()
    elif (modelName.strip() == "SwinV2"):
      bestRecord["ModelName"] = "SwinTransformerV2"
      modelMetrics["SwinTransformerV2"] = bestRecord.to_dict()
    else:
      bestRecord["ModelName"] = modelName.strip()
      modelMetrics[modelName] = bestRecord.to_dict()
    fprint(f"Best {targetMetric} for {modelName}: {bestRecord[targetMetric]}")

  # Extract the data dir from the configs.
  datasetPath = config.get("DataDir", "./data")
  fprint("Dataset path:", datasetPath)

  # Create the data pipeline to get the dataloaders and class names.
  dataPipeline = PyTorchFolderBasedDataPipeline(
    dataDir=datasetPath,
    imageSize=int(config.get("ImageSize", 224))
  )
  numClasses = len(dataPipeline.classNames)
  fprint(f"Detected number of classes: {numClasses}.")

  devicePref = config.get("Device", "auto")
  # Determine the computation device.
  if (devicePref == "auto"):
    # Use CUDA if available, otherwise CPU.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the specified device.
    device = devicePref
  fprint(f"Using device: {device}.")

  # Define the output directory for saving results and plots.
  outputDirectory = Path(baseOutputDir) / "InferenceEfficiencyProfiling"

  # Initialize a list to store the profiling results.
  profilingResults = []

  # Iterate through each model name in the list.
  for modelName in list(modelMetrics.keys()):
    # Determine effective image size based on model.
    imageSize = int(config.get("ImageSize", 224))
    effectiveImageSize = imageSize
    if (modelName == "SwinTransformerV2" or modelName == "SwinV2"):
      effectiveImageSize = 256
      fprint(f"Detected SwinTransformerV2. Overriding image size to {effectiveImageSize}.")

    # Create a dummy input tensor for profiling the models.
    dummyInput = torch.randn(1, 3, effectiveImageSize, effectiveImageSize)

    # Build the model using the predefined pipeline function.
    model, _ = BuildViTModel(modelName, numClasses, device, effectiveImageSize)

    # Profile the model efficiency using the HMB profiler.
    metrics = ProfileModelEfficiency(
      model,
      dummyInput,
      device,
      optimizerType="Adam",
      isTransformer=False,
      checkpointing=False,
      deviceFLOPSGFLOPS=None,
      datasetSize=None,
      trainingMultiplier=3.0,
      runMicroBenchmark=True
    )

    # Add the model name to the metrics dictionary.
    metrics["ModelName"] = modelName

    # Add the model metric value to the metrics dictionary.
    metrics[targetMetric] = modelMetrics[modelName][targetMetric]

    # Append the metrics dictionary to the results list.
    profilingResults.append(metrics)

    # Print the profiling status for the current model.
    fprint("Profiled " + modelName + ":")

    # Print the total parameter count.
    fprint("  Parameters: " + str(metrics["ParameterCount"]))

    # Print the average latency in milliseconds.
    fprint("  Latency: " + str(round(metrics["AverageLatencyMs"], 4)) + " ms")

    # Print the peak inference memory in megabytes.
    fprint("  Inference Memory: " + str(round(metrics["PeakMemoryMb"], 2)) + " MB")

    # Print the total training memory in megabytes.
    fprint("  Training Memory: " + str(round(metrics["TrainingMemoryMb"], 2)) + " MB")

    # Print the total GFLOPs.
    fprint("  GFLOPs: " + str(round(metrics["TotalGFLOPs"], 4)))

    # Calculate and print the inference throughput safely.
    throughputValue = metrics["InferenceSamplesPerSec"]
    throughputString = str(round(throughputValue, 2)) if (throughputValue) else "N/A"
    fprint("  Throughput: " + throughputString + " samples/sec")

  # Convert the results list to a pandas DataFrame for analysis.
  resultsDataFrame = pandas.DataFrame(profilingResults)

  # Create the efficiency plotter instance with the results.
  plotter = EfficiencyPlotter(resultsDataFrame, outputDirectory, metricName=targetMetric)

  # Generate the multi-metric Pareto front visualization.
  plotter.PlotParetoFrontMultiMetric()

  # Generate the parameter count comparison visualization.
  plotter.PlotParameterCount()

  # Generate the latency comparison visualization.
  plotter.PlatencyComparison()

  # Generate the stacked memory breakdown visualization.
  plotter.PlotMemoryBreakdownStacked()

  # Generate the GFLOPs comparison visualization.
  plotter.PlotGFLOPsComparison()

  # Generate the throughput comparison visualization.
  plotter.PlotThroughputComparison()

  # Generate the memory efficiency visualization.
  plotter.PlotMemoryEfficiency()

  # Generate the training versus inference memory visualization.
  plotter.PlotTrainingVsInferenceMemory()

  # Generate the metrics correlation heatmap visualization.
  plotter.PlotMetricsCorrelationHeatmap()

  # Generate the top layers FLOPs visualization.
  plotter.PlotTopLayersFlops()

  # Generate the efficiency summary dashboard visualization.
  plotter.PlotEfficiencySummaryDashboard()

  # Create the output path object for saving files.
  outputPath = Path(outputDirectory)

  # Create the output directory if it does not already exist.
  outputPath.mkdir(parents=True, exist_ok=True)

  # Iterate through each row in the results DataFrame.
  for _, row in resultsDataFrame.iterrows():
    effectiveImageSize = int(config.get("ImageSize", 224))
    # Create a profiler instance to handle JSON saving.
    profiler = PyTorchModelMemoryProfiler(
      model=None,
      inputShape=(3, effectiveImageSize, effectiveImageSize),
      batchSize=1,
      precision="FP32",
      device=device
    )

    # Define the CamelCase file name for the detailed profile.
    profileFileName = row["ModelName"] + "DetailedProfile.json"

    # Save the detailed memory profile to a JSON file.
    profiler.SaveProfileToJSON(row["MemoryProfile"], outputPath / profileFileName)

  # Print the completion message with the output path.
  fprint("Detailed profiles saved to " + str(outputPath))
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  dataPipeline.Shutdown()
