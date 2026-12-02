# ==============================================================================
# PHASE 16 - ACCURACY-EFFICIENCY PARETO FRONT ANALYSIS.
# ==============================================================================
# Cross-model trade-off analysis continuing from the inference-efficiency
# profiling of Phase9. The phase resolves every model of the experiment grid
# exactly like Phase9 (from RawResults.csv), profiles each model through the
# same HMB efficiency helper (the parameters, the latency, the GFLOPs, the
# memory, and the throughput), and merges the efficiency measurements with the
# cross-seed accuracy distribution of every model (the mean and the standard
# deviation of the StatMetric across the seed runs of RawResults.csv). Two
# validation guards protect the merged table against silent profiler failures
# observed on some architectures:
#   1. When the HMB micro-benchmark returns an invalid latency (zero or
#      non-finite), the latency is re-measured locally with a synchronized
#      warmup-plus-timed forward harness and the model row is stamped with the
#      LocalRemeasure source (the raw HMB value stays in HmbAverageLatencyMs).
#   2. When EfficiencyPareto.RecountGFLOPs is enabled, the inference cost is
#      recounted with the attention-aware PyTorch flop counter (multiply-
#      accumulate convention), which restores the literature-comparable GFLOPs
#      of the transformer architectures the layer-level profiler undercounts
#      (the raw HMB value stays in HmbTotalGFLOPs).
# The merged table powers:
#   1. The Pareto front of the accuracy against every configured efficiency
#      dimension (the non-dominated models that no other model beats in both
#      accuracy and the dimension simultaneously).
#   2. The efficiency-ratio rankings (the accuracy per millisecond, per GFLOP,
#      per million parameters, and per megabyte of inference memory).
#   3. The trade-off figures with the Pareto members highlighted and the
#      cross-seed accuracy error bars.
# All knobs come from the optional EfficiencyPareto section of
# config.pytorch.yaml (every key defaults to a sensible value, so the section
# can be omitted entirely).

# Import the argparse module for command-line interface.
import argparse
# Import the json module for the summary serialization.
import json
# Import the operating system module for filesystem paths.
import os
# Import the time module for the CPU latency measurement.
import time
# Import the pathlib module for filesystem paths.
from pathlib import Path

# Import the matplotlib plotting interface.
import matplotlib.pyplot as plt
# Import NumPy for numerical array operations.
import numpy
# Import the pandas library for tabular outputs.
import pandas
# Import the pandas library under the conventional alias.
import pandas as pd
# Import PyTorch for the device resolution.
import torch
# Import the HMB efficiency profiling example.
from HMB.Examples.ModelsInferenceEfficiencyProfiling import ProfileModelEfficiency
# Import the HMB initializations used by the pipeline phases.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the HMB figure-saving helper.
from HMB.PlotsHelper import SaveMatplotlibFigure
# Import the HMB model builder used by the analysis phases.
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
# Import the HMB console printer and configuration reader.
from HMB.Utils import fprint, ReadProjectConfig

# Import the data pipeline of the main pipeline module.
from Phase1_PyTorchPretrainedViTPipeline import PyTorchFolderBasedDataPipeline


# Define the function to resolve the Pareto front of one efficiency dimension.
def ResolveParetoFront(tableFrame, dimensionKey, accuracyKey):
  r'''
  Resolve the non-dominated models of the accuracy-versus-dimension front.

  A model is dominated when another model reaches at least the same accuracy
  while consuming at most the same amount of the efficiency dimension (with at
  least one strict improvement); the remaining models form the front.
  '''
  # Resolve the accuracy values of the models.
  accuracyValues = tableFrame[accuracyKey].to_numpy(dtype=numpy.float64)
  # Resolve the efficiency dimension values of the models.
  dimensionValues = tableFrame[dimensionKey].to_numpy(dtype=numpy.float64)
  # Resolve the number of compared models.
  numModels = len(tableFrame)
  # Preallocate the domination flags of the models.
  isOnFront = numpy.ones(numModels, dtype=bool)
  # Iterate over every model pair.
  for modelIndex in range(numModels):
    # Skip the models already resolved as dominated.
    if (not isOnFront[modelIndex]):
      # Continue to the next model.
      continue
    # Iterate over every competing model.
    for competitorIndex in range(numModels):
      # Skip the self comparison.
      if (competitorIndex == modelIndex):
        # Continue to the next competitor.
        continue
      # Check whether the competitor dominates the current model.
      dominated = ((accuracyValues[competitorIndex] >= accuracyValues[modelIndex])
                   and (dimensionValues[competitorIndex] <= dimensionValues[modelIndex])
                   and ((accuracyValues[competitorIndex] > accuracyValues[modelIndex])
                        or (dimensionValues[competitorIndex] < dimensionValues[modelIndex])))
      # Flag the current model as off the front when dominated.
      if (dominated):
        # Mark the current model as dominated.
        isOnFront[modelIndex] = False
        # Break out of the competitor loop.
        break
  # Return the domination flags of the models.
  return isOnFront


# Define the function to measure the inference latency with a synchronized harness.
def MeasureLatencyLocally(model, dummyInput, warmupIterations, measureIterations):
  r'''
  Measure the mean forward latency of the model with warmup and synchronization.

  The harness resolves the device of the model parameters, moves the profiling
  input onto it, warms the model up outside the timed region, and times the
  forward passes with CUDA events on the GPU or a performance counter on the
  CPU. The measurement backs up the HMB micro-benchmark whenever it returns an
  invalid latency for an architecture.
  '''
  # Resolve the device of the model parameters.
  modelDevice = next(model.parameters()).device
  # Move the dummy input onto the device of the model.
  profilingInput = dummyInput.to(modelDevice)
  # Switch the model into evaluation mode.
  model.eval()
  # Warm up the model outside the timed region.
  with torch.inference_mode():
    # Execute the warmup forward passes of the model.
    for _ in range(int(warmupIterations)):
      # Run one forward pass of the model.
      model(profilingInput)
  # Resolve the latency timing strategy by the device type.
  if (modelDevice.type == "cuda"):
    # Synchronize the device before the timed region.
    torch.cuda.synchronize()
    # Create the start CUDA timing event of the timed region.
    startEvent = torch.cuda.Event(enable_timing=True)
    # Create the end CUDA timing event of the timed region.
    endEvent = torch.cuda.Event(enable_timing=True)
    # Record the start event of the timed region.
    startEvent.record()
    # Execute the timed forward passes of the model.
    with torch.inference_mode():
      # Run every timed forward pass of the model.
      for _ in range(int(measureIterations)):
        # Run one forward pass of the model.
        model(profilingInput)
    # Record the end event of the timed region.
    endEvent.record()
    # Synchronize the device after the timed region.
    torch.cuda.synchronize()
    # Resolve the mean latency in milliseconds from the CUDA events.
    latencyMs = startEvent.elapsed_time(endEvent) / float(measureIterations)
  else:
    # Resolve the CPU start timestamp of the timed region.
    startTime = time.perf_counter()
    # Execute the timed forward passes of the model.
    with torch.inference_mode():
      # Run every timed forward pass of the model.
      for _ in range(int(measureIterations)):
        # Run one forward pass of the model.
        model(profilingInput)
    # Resolve the CPU end timestamp of the timed region.
    endTime = time.perf_counter()
    # Resolve the mean latency in milliseconds from the timestamps.
    latencyMs = 1000.0 * (endTime - startTime) / float(measureIterations)
  # Return the measured mean latency in milliseconds.
  return float(latencyMs)


# Define the function to recount the inference cost with the PyTorch flop counter.
def CountInferenceFlops(model, dummyInput):
  r'''
  Count the inference multiply-accumulates of the model with the attention-aware counter.

  The PyTorch flop counter traces every registered operator of the forward
  pass (including the attention matrix products the layer-level profilers
  miss) and counts two floating-point operations per multiply-accumulate, so
  the returned count is converted into the multiply-accumulate convention of
  the literature GFLOPs. The function returns None when the counter is
  unavailable on the installed PyTorch or the forward pass cannot be traced.
  '''
  # Initialize the resolved flop counter implementation.
  flopCounterMode = None
  # Attempt to resolve the modern PyTorch flop counter mode.
  try:
    # Import the flop counter mode from the torch utilities.
    from torch.utils.flop_counter import FlopCounterMode
    # Remember the resolved flop counter mode class.
    flopCounterMode = FlopCounterMode
  # Catch the import failure of the PyTorch build.
  except ImportError:
    # Leave the flop counter unresolved.
    flopCounterMode = None
  # Return the not-available sentinel when no counter implementation resolved.
  if (flopCounterMode is None):
    # Return the not-available sentinel.
    return None
  # Resolve the device of the model parameters.
  modelDevice = next(model.parameters()).device
  # Move the dummy input onto the device of the model.
  profilingInput = dummyInput.to(modelDevice)
  # Switch the model into evaluation mode.
  model.eval()
  # Attempt to trace the forward pass through the flop counter.
  try:
    # Create the silent flop counter mode instance.
    flopCounter = flopCounterMode(display=False)
    # Run the traced forward pass inside the counter mode.
    with flopCounter, torch.inference_mode():
      # Run one forward pass of the model.
      model(profilingInput)
    # Resolve the total counted floating-point operations of the forward pass.
    totalFlops = float(flopCounter.get_total_flops())
  # Catch the tracing failures of exotic architectures.
  except Exception:
    # Return the not-available sentinel.
    return None
  # Convert the true FLOPs (two per multiply-accumulate) into the MAC convention.
  return totalFlops / 2.0


# Define the function to plot the accuracy-versus-dimension trade-off panel.
def PlotParetoPanels(tableFrame, dimensions, accuracyKey, accuracyStdKey, outputDirectory, dpi):
  r'''
  Render the accuracy-versus-dimension subplots with the Pareto members highlighted.
  '''
  # Resolve the number of plotted dimensions.
  numDimensions = len(dimensions)
  # Guard against empty dimension lists.
  if (numDimensions == 0):
    # Print the empty-dimensions disclaimer.
    fprint("No efficiency dimension was profiled. Skipping the Pareto panels.")
    # Return without plotting.
    return
  # Create one subplot per efficiency dimension.
  figure, axes = plt.subplots(1, numDimensions, figsize=(4.4 * numDimensions, 5.2))
  # Normalize the axes into an iterable of single axes.
  axesIterable = numpy.atleast_1d(axes)
  # Iterate over every dimension with its subplot.
  for axis, dimensionKey in zip(axesIterable, dimensions):
    # Resolve the Pareto flags of the dimension.
    frontFlags = tableFrame["Pareto{}".format(dimensionKey)].to_numpy(dtype=bool)
    # Draw the dominated models as light scatter points.
    axis.scatter(tableFrame.loc[~frontFlags, dimensionKey], tableFrame.loc[~frontFlags, accuracyKey],
                 s=42, alpha=0.55, color="#4C72B0", label="Dominated")
    # Draw the Pareto members as bold scatter points.
    axis.scatter(tableFrame.loc[frontFlags, dimensionKey], tableFrame.loc[frontFlags, accuracyKey],
                 s=64, alpha=0.95, color="#C44E52", label="Pareto front", zorder=3)
    # Attach the accuracy error bars of the Pareto members.
    axis.errorbar(tableFrame.loc[frontFlags, dimensionKey], tableFrame.loc[frontFlags, accuracyKey],
                  yerr=tableFrame.loc[frontFlags, accuracyStdKey],
                  fmt="none", ecolor="black", elinewidth=1.0, capsize=3, alpha=0.7, zorder=4)
    # Annotate every model with its name.
    for _, row in tableFrame.iterrows():
      # Place the model name annotation next to its point.
      axis.annotate(str(row["ModelName"]), (row[dimensionKey], row[accuracyKey]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    # Set the axis labels and title.
    axis.set_xlabel(dimensionKey)
    axis.set_ylabel("{} (mean across seeds)".format(accuracyKey))
    axis.set_title("Accuracy vs {}".format(dimensionKey))
    # Add the Pareto legend.
    axis.legend(loc="best", fontsize=8)
    # Add a light grid for readability.
    axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "AccuracyEfficiencyPareto"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Accuracy-efficiency Pareto panels saved to " + str(outputDirectory))


# Define the function to plot the efficiency-ratio rankings.
def PlotEfficiencyRatios(tableFrame, ratioKeys, outputDirectory, dpi):
  r'''
  Render the efficiency-ratio rankings of the models as horizontal bars.
  '''
  # Resolve the number of plotted ratios.
  numRatios = len(ratioKeys)
  # Guard against empty ratio lists.
  if (numRatios == 0):
    # Print the empty-ratios disclaimer.
    fprint("No efficiency ratio was resolved. Skipping the ratio figure.")
    # Return without plotting.
    return
  # Create one subplot per efficiency ratio.
  figure, axes = plt.subplots(1, numRatios, figsize=(4.0 * numRatios, 5.2))
  # Normalize the axes into an iterable of single axes.
  axesIterable = numpy.atleast_1d(axes)
  # Iterate over every ratio with its subplot.
  for axis, ratioKey in zip(axesIterable, ratioKeys):
    # Sort the models by the current ratio in descending order.
    sortedFrame = tableFrame.sort_values(ratioKey, ascending=False)
    # Resolve the bar positions of the sorted models.
    positions = numpy.arange(len(sortedFrame))
    # Draw the horizontal ratio bars.
    axis.barh(positions, sortedFrame[ratioKey], color="#4C72B0", alpha=0.85)
    # Configure the tick positions and labels.
    axis.set_yticks(positions)
    # Assign the real model tick labels.
    axis.set_yticklabels(sortedFrame["ModelName"].astype(str), fontsize=8)
    # Set the axis labels and title.
    axis.set_xlabel(ratioKey)
    axis.set_title(ratioKey)
    # Invert the y-axis so the best model is on top.
    axis.invert_yaxis()
    # Add a light grid for readability.
    axis.grid(True, axis="x", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "EfficiencyRatios"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Efficiency ratio figure saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the accuracy-efficiency Pareto front analysis script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Accuracy-Efficiency Pareto Front Analysis")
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
  # Print the results directory being used.
  fprint("Getting the results from:", baseOutputDir)

  # Extract the target split used for the accuracy aggregation.
  splitName = config.get("TargetSplit", "test")
  # Print the target split being used.
  fprint(f"Using split \"{splitName}\" for the accuracy aggregation.")

  # Define the metric key to analyze.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the analysis.
  fprint("Using metric for the analysis:", metricKey)

  # Extract the efficiency Pareto configuration section.
  paretoConfig = config.get("EfficiencyPareto", {})
  # Read the efficiency dimensions of the Pareto fronts.
  dimensions = [str(dimension) for dimension in paretoConfig.get(
    "Dimensions", ["AverageLatencyMs", "TotalGFLOPs", "ParameterCount", "PeakMemoryMb"])]
  # Read the warmup iterations of the local latency re-measurement.
  latencyWarmupIterations = int(paretoConfig.get("LatencyWarmupIterations", 10))
  # Read the timed iterations of the local latency re-measurement.
  latencyMeasureIterations = int(paretoConfig.get("LatencyMeasureIterations", 100))
  # Read whether the inference GFLOPs are recounted with the PyTorch flop counter.
  recountGflops = bool(paretoConfig.get("RecountGFLOPs", True))
  # Print the recount disclaimer of the GFLOPs column when the recount is enabled.
  if (recountGflops):
    # Explain the recount convention and its limits before the profiling loop.
    fprint("Recounting the inference GFLOPs with the attention-aware PyTorch flop counter (multiply-accumulate "
           "convention; hybrid quantum layers execute outside the traced operators, so their cost appears in the "
           "latency and memory dimensions instead).")
  # Read the figure resolution of the exported figures.
  figureDpi = int(paretoConfig.get("Dpi", 720))

  # Define the path to the raw results CSV file.
  csvRawPath = Path(baseOutputDir) / "RawResults.csv"
  # Check if the raw results CSV file exists.
  if (not csvRawPath.exists()):
    # Raise an error if the file is not found.
    raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Run the main pipeline and Phase2B first.")
  # Read the raw results CSV file.
  records = pd.read_csv(csvRawPath)
  # Check that the configured metric exists in the records.
  if (metricKey not in records.columns):
    # Raise an error when the metric column is missing.
    raise ValueError(f"Target metric '{metricKey}' not found in RawResults.csv columns: {records.columns.tolist()}")
  # Filter the records for the specified split.
  splitRecords = records[records["SplitName"] == splitName.lower().capitalize()]
  # Check if any records were found for the split.
  if (splitRecords.empty):
    # Raise an error if no records are found.
    raise ValueError(f"No records found for split \"{splitName}\" in `RawResults.csv`.")

  # Resolve the unique model names of the experiment grid.
  modelNames = splitRecords["ModelName"].unique().tolist()
  # Print the found models.
  fprint("Found the following models in RawResults.csv:", modelNames)

  # Initialize the dictionary holding the cross-seed accuracy of every model.
  modelAccuracies = {}
  # Iterate over every model name of the grid.
  for modelName in modelNames:
    # Filter the records of the current model.
    modelRecords = splitRecords[splitRecords["ModelName"] == modelName]
    # Resolve the metric values of the model across its seed runs.
    metricValues = pandas.to_numeric(modelRecords[metricKey], errors="coerce").dropna().to_numpy()
    # Normalize the model key like the Phase9 resolution.
    if (modelName.strip() == "Fast"):
      # Store the accuracy under the FastViT key.
      modelAccuracies["FastViT"] = {
        "AccuracyMean": float(numpy.mean(metricValues)),
        "AccuracyStd" : float(numpy.std(metricValues, ddof=1)) if (metricValues.size > 1) else 0.0,
        "NumSeeds"    : int(metricValues.size),
      }
    elif (modelName.strip() == "SwinV2"):
      # Store the accuracy under the SwinTransformerV2 key.
      modelAccuracies["SwinTransformerV2"] = {
        "AccuracyMean": float(numpy.mean(metricValues)),
        "AccuracyStd" : float(numpy.std(metricValues, ddof=1)) if (metricValues.size > 1) else 0.0,
        "NumSeeds"    : int(metricValues.size),
      }
    else:
      # Store the accuracy under the trimmed model key.
      modelAccuracies[modelName.strip()] = {
        "AccuracyMean": float(numpy.mean(metricValues)),
        "AccuracyStd" : float(numpy.std(metricValues, ddof=1)) if (metricValues.size > 1) else 0.0,
        "NumSeeds"    : int(metricValues.size),
      }
    # Print the cross-seed accuracy of the current model.
    fprint("Model {}: {} = {:.6f} +- {:.6f} across {} seed run(s).".format(
      modelName, metricKey, numpy.mean(metricValues),
      numpy.std(metricValues, ddof=1) if (metricValues.size > 1) else 0.0, metricValues.size))

  # Extract the data dir from the configs.
  datasetPath = config.get("DataDir", "./data")
  # Print the dataset path.
  fprint("Dataset path:", datasetPath)

  # Create the data pipeline to get the class names.
  dataPipeline = PyTorchFolderBasedDataPipeline(
    dataDir=datasetPath,
    imageSize=int(config.get("ImageSize", 224))
  )
  # Resolve the number of classes of the dataset.
  numClasses = len(dataPipeline.classNames)
  # Print the detected number of classes.
  fprint(f"Detected number of classes: {numClasses}.")

  # Resolve the computation device preference.
  devicePref = config.get("Device", "auto")
  # Determine the computation device.
  if (devicePref == "auto"):
    # Use CUDA if available, otherwise CPU.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the specified device.
    device = devicePref
  # Print the device being used.
  fprint(f"Using device: {device}.")

  # Define the output directory for the Pareto analysis results.
  outputDirectory = Path(baseOutputDir) / "AccuracyEfficiencyPareto"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)

  # Initialize the list holding the per-model merged records.
  mergedRecords = []
  # Iterate through each resolved model key.
  for modelName in list(modelAccuracies.keys()):
    # Determine the effective image size based on the model.
    effectiveImageSize = int(config.get("ImageSize", 224))
    # Override the image size for the Swin Transformer V2 models.
    if (modelName == "SwinTransformerV2" or modelName == "SwinV2"):
      # Use the fixed SwinTransformerV2 image size.
      effectiveImageSize = 256
      # Print the image size override.
      fprint(f"Detected SwinTransformerV2. Overriding image size to {effectiveImageSize}.")
    # Create a dummy input tensor for profiling the model.
    dummyInput = torch.randn(1, 3, effectiveImageSize, effectiveImageSize)
    # Build the model using the predefined pipeline function.
    model, _ = BuildViTModel(modelName, numClasses, device, effectiveImageSize)
    # Profile the model efficiency using the HMB profiler (the Phase9 protocol).
    efficiencyMetrics = ProfileModelEfficiency(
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
    # Preserve the raw HMB latency of the model.
    hmbLatencyMs = float(efficiencyMetrics["AverageLatencyMs"])
    # Initialize the latency source as the HMB micro-benchmark.
    latencySource = "HmbMicroBenchmark"
    # Validate the latency returned by the HMB micro-benchmark.
    if ((not numpy.isfinite(hmbLatencyMs)) or (hmbLatencyMs <= 0.0)):
      # Print the invalid-latency warning of the current model.
      fprint("The HMB micro-benchmark returned an invalid latency ({:.4f} ms) for {}. Re-measuring locally with "
             "{} warmup and {} timed forward passes.".format(
        hmbLatencyMs, modelName, latencyWarmupIterations, latencyMeasureIterations))
      # Re-measure the latency with the synchronized local harness.
      measuredLatencyMs = MeasureLatencyLocally(model, dummyInput, latencyWarmupIterations, latencyMeasureIterations)
      # Raise the loud re-measurement failure instead of writing a silent zero.
      if ((not numpy.isfinite(measuredLatencyMs)) or (measuredLatencyMs <= 0.0)):
        # Raise the informative latency failure of the current model.
        raise RuntimeError(
          "The local latency re-measurement of {} returned {}. The efficiency profiling cannot "
          "continue with an invalid latency.".format(modelName, measuredLatencyMs))
      # Stamp the local re-measurement source of the latency.
      latencySource = "LocalRemeasure"
    else:
      # Keep the valid HMB latency of the model.
      measuredLatencyMs = hmbLatencyMs
    # Preserve the raw HMB GFLOPs of the model.
    hmbGflops = float(efficiencyMetrics["TotalGFLOPs"])
    # Initialize the resolved inference cost with the HMB value.
    totalGflops = hmbGflops
    # Initialize the GFLOPs accounting method of the model.
    flopsMethod = "HmbProfiler"
    # Recount the inference cost with the attention-aware flop counter when enabled.
    if (recountGflops):
      # Count the inference multiply-accumulates with the PyTorch counter.
      countedFlops = CountInferenceFlops(model, dummyInput)
      # Validate the recounted cost before adopting it.
      if ((countedFlops is not None) and (countedFlops > 0.0)):
        # Adopt the recounted GFLOPs of the model.
        totalGflops = countedFlops / 1e9
        # Stamp the PyTorch flop counter accounting method.
        flopsMethod = "TorchFlopCounter"
      else:
        # Print the recount-unavailable disclaimer of the current model.
        fprint("The PyTorch flop counter is unavailable for {} - keeping the HMB GFLOPs ({:.4f}).".format(
          modelName, hmbGflops))
    # Resolve the throughput of the model reported by the HMB profiler.
    throughputValue = efficiencyMetrics.get("InferenceSamplesPerSec")
    # Fill a missing throughput from the resolved mean latency.
    if ((not throughputValue) and (measuredLatencyMs > 0.0)):
      # Derive the throughput from the resolved mean latency.
      throughputValue = 1000.0 / measuredLatencyMs
    # Merge the efficiency metrics with the cross-seed accuracy of the model.
    mergedRecord = {
      "ModelName"             : modelName,
      "AccuracyMean"          : modelAccuracies[modelName]["AccuracyMean"],
      "AccuracyStd"           : modelAccuracies[modelName]["AccuracyStd"],
      "NumSeeds"              : modelAccuracies[modelName]["NumSeeds"],
      "ParameterCount"        : float(efficiencyMetrics["ParameterCount"]),
      "AverageLatencyMs"      : float(measuredLatencyMs),
      "HmbAverageLatencyMs"   : float(hmbLatencyMs),
      "LatencySource"         : latencySource,
      "TotalGFLOPs"           : float(totalGflops),
      "HmbTotalGFLOPs"        : float(hmbGflops),
      "FlopsMethod"           : flopsMethod,
      "PeakMemoryMb"          : float(efficiencyMetrics["PeakMemoryMb"]),
      "TrainingMemoryMb"      : float(efficiencyMetrics["TrainingMemoryMb"]),
      "InferenceSamplesPerSec": float(throughputValue) if (throughputValue) else float("nan"),
    }
    # Append the merged record of the model.
    mergedRecords.append(mergedRecord)
    # Print the profiling status of the current model with the measurement sources.
    fprint("Profiled {}: parameters={:,.0f}, latency={:.4f} ms ({}), GFLOPs={:.4f} ({}), peak memory={:.2f} MB.".format(
      modelName, mergedRecord["ParameterCount"], mergedRecord["AverageLatencyMs"], latencySource,
      mergedRecord["TotalGFLOPs"], flopsMethod, mergedRecord["PeakMemoryMb"]))

  # Raise an informative error when no model completed the profiling.
  if (not mergedRecords):
    # Raise the empty-study failure.
    raise RuntimeError("No model of RawResults.csv completed the efficiency profiling.")
  # Convert the merged records into a DataFrame.
  tableFrame = pandas.DataFrame(mergedRecords)

  # Compute the Pareto flags of every configured efficiency dimension.
  for dimensionKey in dimensions:
    # Validate the dimension column of the merged table.
    if (dimensionKey not in tableFrame.columns):
      # Print the missing-dimension disclaimer and skip it.
      fprint(f"Efficiency dimension \"{dimensionKey}\" not found in the profiling outputs. Skipping it.")
      # Continue to the next dimension.
      continue
    # Resolve the Pareto front flags of the dimension.
    frontFlags = ResolveParetoFront(tableFrame, dimensionKey, "AccuracyMean")
    # Stamp the Pareto flags onto the merged table.
    tableFrame["Pareto{}".format(dimensionKey)] = frontFlags
    # Print the Pareto members of the dimension.
    fprint("Pareto front of {}: {}.".format(dimensionKey,
                                            ", ".join(
                                              tableFrame.loc[frontFlags, "ModelName"].astype(str).tolist()) or "none"))

  # Compute the efficiency ratios of every model.
  tableFrame["AccuracyPerMs"] = tableFrame["AccuracyMean"] / tableFrame["AverageLatencyMs"]
  # Compute the efficiency ratios of every model.
  tableFrame["AccuracyPerGFLOP"] = tableFrame["AccuracyMean"] / tableFrame["TotalGFLOPs"]
  # Compute the efficiency ratios of every model.
  tableFrame["AccuracyPerMillionParameters"] = tableFrame["AccuracyMean"] / (tableFrame["ParameterCount"] / 1e6)
  # Compute the efficiency ratios of every model.
  tableFrame["AccuracyPerMemoryMb"] = tableFrame["AccuracyMean"] / tableFrame["PeakMemoryMb"]
  # Export the merged accuracy-efficiency table.
  tableFrame.to_csv(outputDirectory / "AccuracyEfficiencyTable.csv", index=False)

  # Plot the accuracy-versus-dimension Pareto panels.
  PlotParetoPanels(tableFrame, dimensions, "AccuracyMean", "AccuracyStd", outputDirectory, figureDpi)
  # Plot the efficiency-ratio rankings of the models.
  PlotEfficiencyRatios(tableFrame, [
    "AccuracyPerMs", "AccuracyPerGFLOP", "AccuracyPerMillionParameters", "AccuracyPerMemoryMb"],
                       outputDirectory, figureDpi)

  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "TargetSplit"             : splitName,
    "Objective"               : metricKey,
    "Dimensions"              : dimensions,
    "LatencyWarmupIterations" : latencyWarmupIterations,
    "LatencyMeasureIterations": latencyMeasureIterations,
    "RecountGFLOPs"           : recountGflops,
    "NumModels"               : len(mergedRecords),
    "ParetoFronts"            : {dimensionKey: tableFrame.loc[tableFrame["Pareto{}".format(dimensionKey)], "ModelName"]
    .astype(str).tolist() for dimensionKey in dimensions
                                 if ("Pareto{}".format(dimensionKey) in tableFrame.columns)},
    "Models"                  : tableFrame.to_dict(orient="records"),
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "AccuracyEfficiencyParetoSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the completion message.
  fprint("Accuracy-efficiency Pareto front analysis complete. Results saved to " + str(outputDirectory))
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  dataPipeline.Shutdown()
