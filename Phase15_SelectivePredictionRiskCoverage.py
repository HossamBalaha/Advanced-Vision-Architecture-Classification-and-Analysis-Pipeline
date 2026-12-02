# ==============================================================================
# PHASE 15 - SELECTIVE PREDICTION AND RISK-COVERAGE ANALYSIS.
# ==============================================================================
# Selective-prediction analysis of the exported per-sample prediction
# probabilities of the reference experiment (resolved exactly like the other
# analysis phases through RawResults.csv and the StatMetric key). The phase
# ranks every sample of every seed run by the model confidence (the maximum
# predicted probability) and sweeps the coverage of the most-confident
# predictions, answering the safety question of how much accuracy improves when
# the model may abstain:
#   1. The risk-coverage curve and its integral (AURC) of every seed run, the
#      excess AURC against the optimal ordering (E-AURC), and the cross-seed
#      mean curve with its spread.
#   2. The minimal coverage achieving every configured target accuracy.
#   3. The per-class retention at those coverage points - which classes remain
#      covered and which are abandoned when the model abstains.
# All knobs come from the optional SelectivePrediction section of
# config.pytorch.yaml (every key defaults to a sensible value, so the section
# can be omitted entirely).

# Import the argparse module for command-line interface.
import argparse
# Import the ast module for parsing the serialized probability lists.
import ast
# Import the json module for the summary serialization.
import json
# Import the operating system module for filesystem paths.
import os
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
# Import the HMB initializations used by the pipeline phases.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the HMB figure-saving helper.
from HMB.PlotsHelper import SaveMatplotlibFigure
# Import the HMB console printer and configuration reader.
from HMB.Utils import fprint, ReadProjectConfig


# Define the function to resolve the real dataset class names of the label indexes.
def ResolveClassNames(dataDir, numClasses):
  r'''
  Resolve the real class names of the label indexes from the dataset directory.

  The mapping follows the folder-based dataset layout of the main pipeline: the
  class subdirectories (in alphabetical order) of the train split - or of a flat
  class-folder layout - define the label indexes. A generic fallback naming is
  returned when the dataset directory is unreachable or its class count does
  not match the prediction tables.
  '''
  # Initialize the resolved mapping with the generic fallback naming.
  classNamesMapping = {classIndex: "Class-{}".format(classIndex) for classIndex in range(int(numClasses))}
  # Attempt to resolve the real names from the dataset directory.
  try:
    # Resolve the dataset root directory as a Path object.
    rootDirectory = Path(dataDir)
    # Prefer the train split directory when the split layout is available.
    classDirectories = sorted([entry for entry in (rootDirectory / "train").iterdir() if (entry.is_dir())]) \
      if ((rootDirectory / "train").is_dir()) else \
      sorted([entry for entry in rootDirectory.iterdir()
              if (entry.is_dir() and (entry.name.lower() not in ("train", "val", "test")))])
    # Keep the resolved names only when the class count matches the predictions.
    if (len(classDirectories) == int(numClasses)):
      # Build the index-to-name mapping from the sorted class directories.
      classNamesMapping = {classIndex: directory.name for classIndex, directory in enumerate(classDirectories)}
      # Print the resolved class names.
      fprint("Resolved real class names:", list(classNamesMapping.values()))
    else:
      # Print the fallback disclaimer when the class count mismatches.
      fprint(f"Dataset class count ({len(classDirectories)}) does not match the predictions ({numClasses}). "
             "Falling back to generic class names.")
  except Exception:
    # Print the fallback disclaimer when the dataset directory is unreachable.
    fprint("The dataset directory is unreachable. Falling back to generic class names.")
  # Return the resolved class names mapping.
  return classNamesMapping


# Define the function to load the detailed prediction table of a split.
def LoadDetailedPredictions(csvPath):
  r'''
  Load the per-sample ground-truth labels, sample indexes, and predicted
  probability matrices from a detailed predictions CSV of the main pipeline.
  '''
  # Print the table being loaded.
  fprint(f"Loading detailed predictions from: {csvPath}")
  # Read the detailed prediction table into a DataFrame.
  predictionsFrame = pandas.read_csv(csvPath)
  # Initialize the list holding the per-sample indexes.
  sampleIndexes = []
  # Initialize the list holding the ground-truth labels.
  actualLabels = []
  # Initialize the list holding the parsed probability vectors.
  predictedProbabilities = []
  # Iterate over every exported prediction row.
  for _, row in predictionsFrame.iterrows():
    # Append the sample index of the current row.
    sampleIndexes.append(int(row["Index"]))
    # Append the ground-truth label of the current row.
    actualLabels.append(int(row["Actual"]))
    # Parse the serialized probability list of the current row.
    probabilityList = ast.literal_eval(row["PredProb"])
    # Append the parsed probability vector.
    predictedProbabilities.append(probabilityList)
  # Convert the collected labels into a NumPy array.
  yTrueArray = numpy.array(actualLabels, dtype=numpy.int64)
  # Convert the collected probability vectors into a matrix.
  probabilitiesMatrix = numpy.array(predictedProbabilities, dtype=numpy.float64)
  # Convert the collected indexes into a NumPy array.
  indexArray = numpy.array(sampleIndexes, dtype=numpy.int64)
  # Return the indexes, the labels, and the probability matrix.
  return indexArray, yTrueArray, probabilitiesMatrix


# Define the function to compute the selective-prediction statistics of a seed.
def ComputeSelectiveStatistics(yTrue, probabilities):
  r'''
  Compute the confidence ranking, the risk-coverage curve, and the AURC of one seed.
  '''
  # Resolve the model confidence of every sample (the maximum probability).
  confidences = numpy.max(probabilities, axis=1)
  # Resolve the hard predictions of every sample.
  predictions = numpy.argmax(probabilities, axis=1)
  # Resolve the correctness indicator of every sample.
  correctness = (predictions == yTrue).astype(numpy.float64)
  # Resolve the number of samples of the seed run.
  numSamples = int(yTrue.shape[0])
  # Sort the samples by descending confidence (ties keep a stable order).
  order = numpy.argsort(-confidences, kind="stable")
  # Resolve the cumulative correctness along the confidence ranking.
  cumulativeCorrect = numpy.cumsum(correctness[order])
  # Resolve the coverage fractions along the ranking.
  coverageGrid = numpy.arange(1, numSamples + 1, dtype=numpy.float64) / numSamples
  # Resolve the accuracy at every coverage point.
  accuracyCurve = cumulativeCorrect / numpy.arange(1, numSamples + 1, dtype=numpy.float64)
  # Resolve the risk (the error rate) at every coverage point.
  riskCurve = 1.0 - accuracyCurve
  # Compute the area under the risk-coverage curve (the mean risk over coverages).
  aurc = float(numpy.mean(riskCurve))
  # Resolve the number of erroneous samples of the seed run.
  numErrors = int(numSamples - correctness.sum())
  # Resolve the optimal cumulative correctness (all correct samples first).
  optimalCumulative = numpy.minimum(numpy.arange(1, numSamples + 1), int(correctness.sum()))
  # Resolve the optimal accuracy at every coverage point.
  optimalAccuracy = optimalCumulative / numpy.arange(1, numSamples + 1, dtype=numpy.float64)
  # Compute the optimal AURC of the error-free ordering.
  optimalAurc = float(numpy.mean(1.0 - optimalAccuracy))
  # Compute the excess AURC against the optimal ordering.
  eaurc = float(aurc - optimalAurc)
  # Return the selective statistics of the seed run.
  return {
    "Confidences": confidences,
    "Order"      : order,
    "Correctness": correctness,
    "Coverage"   : coverageGrid,
    "Accuracy"   : accuracyCurve,
    "Risk"       : riskCurve,
    "AURC"       : aurc,
    "EAURC"      : eaurc,
    "NumSamples" : numSamples,
    "NumErrors"  : numErrors,
  }


# Define the function to resolve the minimal coverage achieving a target accuracy.
def ResolveCoverageAtTarget(accuracyCurve, coverageGrid, targetAccuracy):
  r'''
  Resolve the minimal coverage whose accuracy still reaches the target.
  '''
  # Locate the coverage points reaching the target accuracy.
  reachingMask = (accuracyCurve >= targetAccuracy)
  # Return the not-a-number sentinel when the target is never reached.
  if (not reachingMask.any()):
    # Return the unattainable sentinel.
    return float("nan"), float("nan")
  # Resolve the last coverage point still reaching the target.
  lastIndex = numpy.nonzero(reachingMask)[0][-1]
  # Return the minimal coverage and its confidence threshold.
  return float(coverageGrid[lastIndex]), float("nan")


# Define the function to plot the risk-coverage curves of the seed runs.
def PlotRiskCoverageCurves(seedStatistics, outputDirectory, dpi):
  r'''
  Render the risk-coverage curves of the seed runs with their mean curve.
  '''
  # Create the risk-coverage figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.2))
  # Iterate over every seed statistics bundle.
  for statistics in seedStatistics:
    # Draw the thin per-seed risk-coverage curve.
    axis.plot(statistics["Coverage"], statistics["Risk"], lw=1.0, alpha=0.45,
              label=statistics["Seed"])
  # Interpolate every seed curve onto the common mean-coverage grid.
  commonGrid = numpy.linspace(0.0, 1.0, 200)
  # Collect the interpolated risk curves of the seeds.
  interpolatedRisks = numpy.stack([
    numpy.interp(commonGrid, statistics["Coverage"], statistics["Risk"]) for statistics in seedStatistics])
  # Draw the bold mean risk-coverage curve.
  axis.plot(commonGrid, numpy.mean(interpolatedRisks, axis=0), lw=2.8, color="black", label="Mean across seeds")
  # Set the axis labels and title.
  axis.set_xlabel("Coverage (fraction of the most-confident predictions)")
  axis.set_ylabel("Risk (error rate)")
  axis.set_title("Risk-coverage curves of the seed runs")
  # Clamp the axes to their meaningful ranges.
  axis.set_xlim([0.0, 1.0])
  # Clamp the axes to their meaningful ranges.
  axis.set_ylim([0.0, 1.0])
  # Add the seed legend.
  axis.legend(loc="upper left", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "RiskCoverageCurves"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Risk-coverage curves saved to " + str(outputDirectory))


# Define the function to plot the accuracy-coverage curves with the targets.
def PlotAccuracyCoverageCurves(seedStatistics, targetAccuracies, outputDirectory, dpi):
  r'''
  Render the mean accuracy-coverage curve with the target horizontal lines.
  '''
  # Create the accuracy-coverage figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.2))
  # Interpolate every seed curve onto the common mean-coverage grid.
  commonGrid = numpy.linspace(0.0, 1.0, 200)
  # Collect the interpolated accuracy curves of the seeds.
  interpolatedAccuracies = numpy.stack([
    numpy.interp(commonGrid, statistics["Coverage"], statistics["Accuracy"]) for statistics in seedStatistics])
  # Resolve the mean accuracy at every common coverage point.
  meanAccuracies = numpy.mean(interpolatedAccuracies, axis=0)
  # Draw the mean accuracy-coverage curve.
  axis.plot(commonGrid, meanAccuracies, lw=2.8, color="#4C72B0", label="Mean across seeds")
  # Draw the per-seed thin accuracy-coverage curves.
  for statistics in seedStatistics:
    # Draw the thin per-seed accuracy-coverage curve.
    axis.plot(statistics["Coverage"], statistics["Accuracy"], lw=0.8, alpha=0.35)
  # Draw the horizontal target accuracy lines.
  for targetAccuracy in targetAccuracies:
    # Draw the horizontal line of the current target.
    axis.axhline(targetAccuracy, linestyle="--", lw=1.1, alpha=0.8, color="gray")
    # Annotate the target line.
    axis.text(0.005, targetAccuracy + 0.005, "Target {:.0%}".format(targetAccuracy), fontsize=8, color="gray")
  # Set the axis labels and title.
  axis.set_xlabel("Coverage (fraction of the most-confident predictions)")
  axis.set_ylabel("Accuracy")
  axis.set_title("Accuracy-coverage trade-off (dashed lines: configured targets)")
  # Clamp the axes to their meaningful ranges.
  axis.set_xlim([0.0, 1.0])
  # Clamp the axes to their meaningful ranges.
  axis.set_ylim([0.0, 1.05])
  # Add the mean legend.
  axis.legend(loc="lower left", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "AccuracyCoverageCurves"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Accuracy-coverage curves saved to " + str(outputDirectory))


# Define the function to plot the AURC and E-AURC bars of the seed runs.
def PlotAurcBars(seedStatistics, outputDirectory, dpi):
  r'''
  Render the AURC and E-AURC of every seed run as grouped bars.
  '''
  # Resolve the number of plotted seed runs.
  numSeeds = len(seedStatistics)
  # Create the grouped bar figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.2 * numSeeds + 2.0), 5.0))
  # Resolve the bar positions.
  positions = numpy.arange(numSeeds)
  # Draw the AURC bars.
  axis.bar(positions - 0.2, [statistics["AURC"] for statistics in seedStatistics], width=0.4,
           color="#4C72B0", alpha=0.9, label="AURC")
  # Draw the E-AURC bars.
  axis.bar(positions + 0.2, [statistics["EAURC"] for statistics in seedStatistics], width=0.4,
           color="#DD8452", alpha=0.9, label="E-AURC")
  # Configure the tick positions and labels.
  axis.set_xticks(positions)
  # Assign the real seed-run tick labels.
  axis.set_xticklabels([statistics["Seed"] for statistics in seedStatistics], rotation=30, ha="right")
  # Set the axis labels and title.
  axis.set_xlabel("Seed Run")
  axis.set_ylabel("Area under the risk-coverage curve")
  axis.set_title("Selective-prediction quality per seed run (lower is better)")
  # Add the legend.
  axis.legend(loc="best")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "AurcBars"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("AURC bars saved to " + str(outputDirectory))


# Define the function to plot the per-class retention at the strictest target.
def PlotClassRetention(classRetentionRows, targetAccuracy, outputDirectory, dpi):
  r'''
  Render the per-class mean retention at the strictest configured target.
  '''
  # Resolve the number of plotted classes.
  numClasses = len(classRetentionRows)
  # Guard against empty retention profiles.
  if (numClasses == 0):
    # Print the empty-profile disclaimer.
    fprint("No per-class retention was resolved. Skipping the retention figure.")
    # Return without plotting.
    return
  # Create the per-class retention figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * numClasses + 3.0), 5.2))
  # Resolve the class bar positions.
  positions = numpy.arange(numClasses)
  # Draw the mean retention bars with the cross-seed whiskers.
  axis.bar(positions, [row["MeanRetention"] for row in classRetentionRows],
           yerr=[row["StdRetention"] for row in classRetentionRows], capsize=4,
           color="#4C72B0", alpha=0.85)
  # Configure the tick positions and labels.
  axis.set_xticks(positions)
  # Assign the real class tick labels.
  axis.set_xticklabels([row["Class"] for row in classRetentionRows], rotation=30, ha="right")
  # Set the axis labels and title.
  axis.set_xlabel("Class")
  axis.set_ylabel("Mean retained fraction at the {:.0%} target".format(targetAccuracy))
  axis.set_title("Per-class retention when abstaining to reach the {:.0%} target".format(targetAccuracy))
  # Clamp the y-axis to the unit interval.
  axis.set_ylim([0.0, 1.05])
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "ClassRetention"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Class retention figure saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the selective prediction and risk-coverage analysis script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Selective Prediction Risk-Coverage Analysis")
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

  # Extract the split used for the selective-prediction analysis.
  splitName = config.get("TargetSplit", "test")
  # Print the split being analyzed.
  fprint(f"Using split \"{splitName}\" for the selective-prediction analysis.")

  # Define the metric key used for the reference-experiment ranking.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the ranking.
  fprint("Using metric for the reference experiment:", metricKey)

  # Extract the selective prediction configuration section.
  selectiveConfig = config.get("SelectivePrediction", {})
  # Read the target accuracies whose minimal coverage is resolved.
  targetAccuracies = [float(target) for target in selectiveConfig.get(
    "TargetAccuracies", [0.99, 0.95, 0.90])]
  # Read the figure resolution of the exported figures.
  figureDpi = int(selectiveConfig.get("Dpi", 720))

  # Define the path to the raw results CSV file.
  csvRawPath = Path(baseOutputDir) / "RawResults.csv"
  # Check if the raw results CSV file exists.
  if (not csvRawPath.exists()):
    # Raise an error if the file is not found.
    raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Cannot determine the reference experiment.")
  # Read the raw results CSV file.
  records = pd.read_csv(csvRawPath)
  # Filter the records for the specified split.
  splitRecords = records[records["SplitName"] == splitName.lower().capitalize()]
  # Check if any records were found for the split.
  if (splitRecords.empty):
    # Raise an error if no records are found.
    raise ValueError(f"No records found for split \"{splitName}\" in `RawResults.csv`.")
  # Select the ranking metric of the reference experiment.
  rankingMetric = metricKey if (metricKey in splitRecords.columns) else "Weighted Accuracy"
  # Find the index of the best record based on the ranking metric.
  bestRecordIdx = splitRecords.loc[splitRecords[rankingMetric].idxmax()]
  # Define the experiments directory containing the seed folders.
  experimentsDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"]
  # Define the output directory for the selective-prediction results.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / "SelectivePrediction"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)
  # Print the experiments directory being analyzed.
  fprint("Analyzing the experiment:", experimentsDirectory)

  # Initialize the list holding the per-seed selective statistics.
  seedStatistics = []
  # Iterate through each seed directory in sorted order for deterministic pairing.
  for seedDir in sorted(experimentsDirectory.iterdir()):
    # Skip entries that are not directories.
    if (not seedDir.is_dir()):
      # Continue to the next directory.
      continue
    # Skip directories that are not seed-run folders carrying the split folder.
    if (not (seedDir / splitName.lower().capitalize()).is_dir()):
      # Continue silently to the next directory (not a seed run folder).
      continue
    # Define the path to the target split predictions of the seed.
    targetCsvPath = seedDir / splitName.lower().capitalize() / f"{splitName.lower().capitalize()}DetailedPredictions.csv"
    # Skip the seed when the target predictions are unavailable.
    if (not targetCsvPath.is_file()):
      # Print the skip reason.
      fprint(f"Skipping {seedDir.name}: the target predictions are missing at {targetCsvPath}.")
      # Continue to the next seed directory.
      continue
    # Print the current seed being processed.
    fprint("Processing seed directory:", seedDir)
    # Load the target split predictions of the seed.
    sampleIndexes, yTrue, probabilities = LoadDetailedPredictions(targetCsvPath)
    # Compute the selective statistics of the seed run.
    statistics = ComputeSelectiveStatistics(yTrue, probabilities)
    # Stamp the seed name onto the statistics bundle.
    statistics["Seed"] = seedDir.name
    # Stamp the labels onto the statistics bundle.
    statistics["Labels"] = yTrue
    # Extend the per-seed statistics list.
    seedStatistics.append(statistics)
    # Print the selective summary of the current seed.
    fprint("{}: AURC={:.6f}, E-AURC={:.6f} over {} samples ({} errors).".format(
      seedDir.name, statistics["AURC"], statistics["EAURC"], statistics["NumSamples"],
      statistics["NumErrors"]))

  # Raise an informative error when no seed run carries the predictions.
  if (not seedStatistics):
    # Raise the empty-study failure.
    raise RuntimeError(
      f"No seed run of '{experimentsDirectory}' carries the {splitName} detailed prediction tables. "
      "Run the main pipeline first.")
  # Resolve the class count from the labels of the first seed run.
  numClasses = int(numpy.max(seedStatistics[0]["Labels"])) + 1
  # Resolve the real class names of the label indexes.
  classMapping = ResolveClassNames(config.get("DataDir", "./data"), numClasses)

  # Initialize the list holding the per-seed report rows.
  perSeedRows = []
  # Iterate over every per-seed statistics bundle.
  for statistics in seedStatistics:
    # Initialize the report row of the seed run.
    seedRow = {
      "Seed"      : statistics["Seed"],
      "AURC"      : statistics["AURC"],
      "EAURC"     : statistics["EAURC"],
      "NumSamples": statistics["NumSamples"],
      "NumErrors" : statistics["NumErrors"],
    }
    # Iterate over every configured target accuracy.
    for targetAccuracy in targetAccuracies:
      # Resolve the minimal coverage reaching the target accuracy.
      coverageAtTarget, _ = ResolveCoverageAtTarget(statistics["Accuracy"], statistics["Coverage"], targetAccuracy)
      # Stamp the minimal coverage onto the report row.
      seedRow["CoverageAt{:.0%}".format(targetAccuracy)] = coverageAtTarget
    # Append the report row of the seed run.
    perSeedRows.append(seedRow)
    # Print the coverage targets of the current seed.
    fprint("{}: {}".format(statistics["Seed"], ", ".join(
      "coverage at {:.0%} target: {}".format(targetAccuracy,
                                             ("{:.2%}".format(seedRow["CoverageAt{:.0%}".format(targetAccuracy)])
                                              if (not numpy.isnan(seedRow["CoverageAt{:.0%}".format(targetAccuracy)]))
                                              else "unattainable"))
      for targetAccuracy in targetAccuracies)) + ".")
  # Convert the per-seed rows into a DataFrame.
  perSeedFrame = pandas.DataFrame(perSeedRows)
  # Export the per-seed selective-prediction table.
  perSeedFrame.to_csv(outputDirectory / "PerSeedSelectivePrediction.csv", index=False)

  # Assemble the per-class retention rows at the strictest target.
  strictestTarget = min(targetAccuracies)
  # Initialize the dictionary of the per-class retention values across seeds.
  classRetentionValues = {classIndex: [] for classIndex in range(numClasses)}
  # Iterate over every per-seed statistics bundle.
  for statistics in seedStatistics:
    # Resolve the minimal coverage reaching the strictest target.
    coverageAtTarget, _ = ResolveCoverageAtTarget(statistics["Accuracy"], statistics["Coverage"], strictestTarget)
    # Skip the seed when the strictest target is unattainable.
    if (numpy.isnan(coverageAtTarget)):
      # Continue to the next seed run.
      continue
    # Resolve the number of retained samples at the minimal coverage.
    numRetained = int(numpy.ceil(coverageAtTarget * statistics["NumSamples"]))
    # Resolve the confidence threshold of the minimal coverage point.
    retentionOrder = statistics["Order"][:numRetained]
    # Resolve the retained mask of every sample.
    retainedMask = numpy.zeros(statistics["NumSamples"], dtype=bool)
    # Mark the retained samples of the minimal coverage.
    retainedMask[retentionOrder] = True
    # Iterate over every class dimension.
    for classIndex in range(numClasses):
      # Resolve the class mask of the current class.
      classMask = (statistics["Labels"] == classIndex)
      # Collect the retention fraction of the class.
      classRetentionValues[classIndex].append(
        float(retainedMask[classMask].mean()) if (classMask.any()) else float("nan"))
  # Assemble the per-class retention profile rows.
  classRetentionRows = []
  # Iterate over every class dimension.
  for classIndex in range(numClasses):
    # Resolve the retention values of the class across the seeds.
    retentionValues = numpy.asarray(classRetentionValues[classIndex], dtype=numpy.float64)
    # Skip the classes without retention measurements.
    if (retentionValues.size == 0):
      # Continue to the next class.
      continue
    # Append the per-class retention row with the real class name.
    classRetentionRows.append({
      "Class"         : classMapping.get(classIndex, "Class-{}".format(classIndex)),
      "TargetAccuracy": strictestTarget,
      "MeanRetention" : float(numpy.nanmean(retentionValues)),
      "StdRetention"  : float(numpy.nanstd(retentionValues, ddof=1)) if (numpy.nanstd(retentionValues) > 0) else 0.0,
      "NumSeeds"      : int(retentionValues.size),
    })
  # Convert the per-class retention rows into a DataFrame.
  classRetentionFrame = pandas.DataFrame(classRetentionRows)
  # Export the per-class retention table.
  classRetentionFrame.to_csv(outputDirectory / "ClassRetention.csv", index=False)

  # Plot the risk-coverage curves of the seed runs.
  PlotRiskCoverageCurves(seedStatistics, outputDirectory, figureDpi)
  # Plot the accuracy-coverage curves with the configured targets.
  PlotAccuracyCoverageCurves(seedStatistics, targetAccuracies, outputDirectory, figureDpi)
  # Plot the AURC and E-AURC bars of the seed runs.
  PlotAurcBars(seedStatistics, outputDirectory, figureDpi)
  # Plot the per-class retention at the strictest target.
  PlotClassRetention(classRetentionRows, strictestTarget, outputDirectory, figureDpi)

  # Aggregate the AURC statistics across the seed runs.
  meanAurc = float(numpy.mean([statistics["AURC"] for statistics in seedStatistics]))
  # Aggregate the E-AURC statistics across the seed runs.
  meanEaurc = float(numpy.mean([statistics["EAURC"] for statistics in seedStatistics]))
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"      : bestRecordIdx["ExperimentName"],
    "TargetSplit"     : splitName,
    "ClassNames"      : [classMapping.get(classIndex, "Class-{}".format(classIndex))
                         for classIndex in range(numClasses)],
    "Seeds"           : [statistics["Seed"] for statistics in seedStatistics],
    "TargetAccuracies": targetAccuracies,
    "MeanAURC"        : meanAurc,
    "MeanEAURC"       : meanEaurc,
    "PerSeedResults"  : perSeedRows,
    "ClassRetention"  : classRetentionRows,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "SelectivePredictionSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the aggregated selective-prediction summary.
  fprint("Aggregated selective prediction across {} seed run(s): mean AURC={:.6f}, mean E-AURC={:.6f}.".format(
    len(seedStatistics), meanAurc, meanEaurc))
  # Print the completion message.
  fprint("Selective prediction and risk-coverage analysis complete. Results saved to " + str(outputDirectory))
