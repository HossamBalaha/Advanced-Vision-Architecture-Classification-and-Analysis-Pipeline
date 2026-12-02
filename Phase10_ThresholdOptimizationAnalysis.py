# ==============================================================================
# PHASE 10 - THRESHOLD OPTIMIZATION ANALYSIS.
# ==============================================================================
# Post-hoc decision-threshold analysis of the exported per-sample prediction
# probabilities. For the reference experiment (resolved exactly like the other
# analysis phases through RawResults.csv and the StatMetric key), every seed run
# of the experiment exports its detailed validation and test prediction tables
# (ValDetailedPredictions.csv and TestDetailedPredictions.csv). The phase tunes
# one probability scale per class on the tuning split (the validation split by
# default) through a coordinate-ascent search over the candidate scale grid,
# maximizing the configured metric; the tuned scales are then applied to the
# target split and compared against the plain argmax baseline. Every seed
# reports the baseline-versus-tuned objective on both splits, the full paired
# bootstrap distribution of the test improvement (with its confidence
# interval), and the per-class precision/recall/F1 deltas, and the phase closes
# with the aggregated cross-seed summary, the per-class scale profiles, and the
# statistical plots of the improvement distributions. All knobs come from the
# optional ThresholdAnalysis section of config.pytorch.yaml (every key defaults
# to a sensible value, so the section can be omitted entirely).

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
# Import the HMB statistical plotting helper.
from HMB.StatisticalAnalysisHelper import PlotMetrics
# Import the HMB console printer and configuration reader.
from HMB.Utils import fprint, ReadProjectConfig
# Import the scikit-learn metrics under the conventional alias.
from sklearn import metrics as sklearnMetrics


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


# Define the function to resolve a metric name into a callable scoring function.
def ResolveMetricFunction(metricKey):
  r'''
  Resolve a human-readable metric name into a callable of the form (yTrue, yPred) -> float.
  '''
  # Define the mapping between fixed metric names and their scoring implementations.
  metricMap = {
    "Accuracy"          : lambda yTrue, yPred: sklearnMetrics.accuracy_score(yTrue, yPred),
    "Weighted Accuracy" : lambda yTrue, yPred: sklearnMetrics.accuracy_score(yTrue, yPred),
    "Balanced Accuracy" : lambda yTrue, yPred: sklearnMetrics.balanced_accuracy_score(yTrue, yPred),
    "Weighted F1"       : lambda yTrue, yPred: sklearnMetrics.f1_score(yTrue, yPred, average="weighted",
                                                                       zero_division=0),
    "Macro F1"          : lambda yTrue, yPred: sklearnMetrics.f1_score(yTrue, yPred, average="macro", zero_division=0),
    "Micro F1"          : lambda yTrue, yPred: sklearnMetrics.f1_score(yTrue, yPred, average="micro", zero_division=0),
    "Weighted Precision": lambda yTrue, yPred: sklearnMetrics.precision_score(yTrue, yPred, average="weighted",
                                                                              zero_division=0),
    "Weighted Recall"   : lambda yTrue, yPred: sklearnMetrics.recall_score(yTrue, yPred, average="weighted",
                                                                           zero_division=0),
    "Cohen Kappa"       : lambda yTrue, yPred: sklearnMetrics.cohen_kappa_score(yTrue, yPred),
    "MCC"               : lambda yTrue, yPred: sklearnMetrics.matthews_corrcoef(yTrue, yPred),
  }
  # Return the resolved scoring function or raise an informative error.
  if (metricKey not in metricMap):
    # Raise a value error listing the supported metric names.
    raise ValueError(f"Unsupported metric \"{metricKey}\". Supported metrics: {list(metricMap.keys())}")
  # Return the matched scoring callable.
  return metricMap[metricKey]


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


# Define the function to apply per-class scales onto a probability matrix.
def ApplyClassScales(probabilities, classScales):
  r'''
  Convert a probability matrix and a per-class scale vector into hard labels.

  A sample is assigned to the class whose probability, multiplied by its scale,
  is the highest - the plain argmax baseline is recovered by the unit scales.
  '''
  # Multiply the probability matrix by the per-class scales and take the argmax.
  return numpy.argmax(numpy.asarray(probabilities) * numpy.asarray(classScales), axis=1)


# Define the function to run the coordinate-ascent scale search.
def OptimizeClassScales(yTrue, probabilities, metricKey, candidateScales, numPasses):
  r'''
  Search the per-class probability scales maximizing the requested metric.

  The search is a deterministic coordinate ascent: starting from the unit
  scales (the argmax baseline), every class scale is re-optimized in turn over
  the candidate grid while the other scales stay fixed, and the sweep repeats
  for the requested number of passes (an early stop triggers when a full sweep
  no longer improves the objective).
  '''
  # Resolve the scoring function of the optimization objective.
  scoreFunction = ResolveMetricFunction(metricKey)
  # Resolve the number of classes from the probability matrix.
  numClasses = int(probabilities.shape[1])
  # Initialize the working scales at the argmax baseline.
  classScales = numpy.ones(numClasses, dtype=numpy.float64)
  # Score the baseline scales.
  bestScore = float(scoreFunction(yTrue, ApplyClassScales(probabilities, classScales)))
  # Initialize the sweep history of the objective values.
  sweepHistory = [bestScore]
  # Iterate over the requested number of coordinate-ascent passes.
  for passIndex in range(int(numPasses)):
    # Flag whether the current sweep improved the objective.
    improved = False
    # Iterate over every class dimension in turn.
    for classIndex in range(numClasses):
      # Resolve the current fixed scale of the class dimension.
      originalScale = float(classScales[classIndex])
      # Initialize the best candidate score of the dimension sweep.
      bestCandidateScore = bestScore
      # Initialize the best candidate scale of the dimension sweep.
      bestCandidateScale = originalScale
      # Iterate over every candidate scale of the configured grid.
      for candidateScale in candidateScales:
        # Skip the candidate equal to the current fixed scale.
        if (numpy.isclose(candidateScale, originalScale)):
          # Continue to the next candidate.
          continue
        # Place the candidate scale onto the working scales.
        classScales[classIndex] = candidateScale
        # Attempt to score the modified scales.
        try:
          # Compute the objective under the modified scales.
          candidateScore = float(scoreFunction(yTrue, ApplyClassScales(probabilities, classScales)))
        # Catch scoring failures caused by degenerate configurations.
        except Exception:
          # Restore the original scale of the dimension.
          classScales[classIndex] = originalScale
          # Continue to the next candidate.
          continue
        # Restore the original scale of the dimension before comparing.
        classScales[classIndex] = originalScale
        # Keep the candidate when it improves the sweep best.
        if (candidateScore > bestCandidateScore):
          # Record the improved candidate score.
          bestCandidateScore = candidateScore
          # Record the improved candidate scale.
          bestCandidateScale = float(candidateScale)
      # Apply the best candidate scale of the dimension sweep.
      classScales[classIndex] = bestCandidateScale
      # Update the running objective when the dimension improved it.
      if (bestCandidateScore > bestScore):
        # Record the improved objective.
        bestScore = bestCandidateScore
        # Flag the sweep as improving.
        improved = True
    # Append the objective of the completed sweep to the history.
    sweepHistory.append(bestScore)
    # Stop early when a full sweep no longer improves the objective.
    if (not improved):
      # Break out of the pass loop.
      break
  # Return the tuned scales, the objective value, and the sweep history.
  return classScales, bestScore, sweepHistory


# Define the function to compute the paired bootstrap improvement distribution.
def ComputeBootstrapDeltaDistribution(yTrue, probabilities, baselineScales, tunedScales,
                                      metricKey, numSamples, randomSeed):
  r'''
  Bootstrap the paired distribution of (tuned metric - baseline metric).

  Every resample scores the baseline and the tuned labels on the same sampled
  indices, so the resulting differences isolate the threshold improvement.
  '''
  # Resolve the scoring function of the optimization objective.
  scoreFunction = ResolveMetricFunction(metricKey)
  # Compute the baseline hard labels once.
  baselineLabels = ApplyClassScales(probabilities, baselineScales)
  # Compute the tuned hard labels once.
  tunedLabels = ApplyClassScales(probabilities, tunedScales)
  # Determine the number of available samples.
  numObservations = int(yTrue.shape[0])
  # Initialize the random generator with the shared bootstrap seed.
  rng = numpy.random.default_rng(randomSeed)
  # Preallocate the array holding the bootstrap improvements.
  deltaValues = numpy.full(numSamples, numpy.nan, dtype=numpy.float64)
  # Iterate over the requested number of bootstrap resamples.
  for sampleIndex in range(numSamples):
    # Draw the paired resample indices with replacement.
    resampleIndices = rng.integers(0, numObservations, size=numObservations)
    # Attempt to score the resample under both labelings.
    try:
      # Compute the baseline metric on the resampled labels.
      baselineValue = float(scoreFunction(yTrue[resampleIndices], baselineLabels[resampleIndices]))
      # Compute the tuned metric on the resampled labels.
      tunedValue = float(scoreFunction(yTrue[resampleIndices], tunedLabels[resampleIndices]))
      # Store the paired improvement of the resample.
      deltaValues[sampleIndex] = tunedValue - baselineValue
    # Catch scoring failures caused by degenerate resamples.
    except Exception:
      # Leave the current entry as NaN to be filtered later.
      continue
  # Return only the finite bootstrap improvements.
  return deltaValues[numpy.isfinite(deltaValues)]


# Define the function to compute the per-class baseline-versus-tuned metrics.
def ComputeClasswiseMetrics(yTrue, baselineLabels, tunedLabels, numClasses, classNames):
  r'''
  Compute the per-class precision, recall, and F1 under both labelings.
  '''
  # Compute the per-class metrics of the baseline labeling.
  baselinePrecision, baselineRecall, baselineF1, _ = sklearnMetrics.precision_recall_fscore_support(
    yTrue, baselineLabels, labels=list(range(numClasses)), zero_division=0)
  # Compute the per-class metrics of the tuned labeling.
  tunedPrecision, tunedRecall, tunedF1, _ = sklearnMetrics.precision_recall_fscore_support(
    yTrue, tunedLabels, labels=list(range(numClasses)), zero_division=0)
  # Initialize the list holding the per-class comparison rows.
  classRows = []
  # Iterate over every class dimension.
  for classIndex in range(numClasses):
    # Append the baseline-versus-tuned row of the current class.
    classRows.append({
      "Class"            : classNames.get(classIndex, "Class-{}".format(classIndex)),
      "BaselinePrecision": float(baselinePrecision[classIndex]),
      "TunedPrecision"   : float(tunedPrecision[classIndex]),
      "BaselineRecall"   : float(baselineRecall[classIndex]),
      "TunedRecall"      : float(tunedRecall[classIndex]),
      "BaselineF1"       : float(baselineF1[classIndex]),
      "TunedF1"          : float(tunedF1[classIndex]),
      "F1Delta"          : float(tunedF1[classIndex] - baselineF1[classIndex]),
      "RecallDelta"      : float(tunedRecall[classIndex] - baselineRecall[classIndex]),
    })
  # Return the per-class comparison rows.
  return classRows


# Define the function to plot the per-class scale profile across the seeds.
def PlotClassScaleHeatmap(scaleMatrix, classCount, outputDirectory, dpi, classNames, seedNames):
  r'''
  Render the (seed x class) heatmap of the tuned probability scales.
  '''
  # Convert the scale matrix into a floating-point array.
  matrix = numpy.asarray(scaleMatrix, dtype=numpy.float64)
  # Create the heatmap figure sized by the class count.
  figure, axis = plt.subplots(figsize=(1.1 * classCount + 3.2, 1.1 * matrix.shape[0] + 2.4))
  # Draw the scale matrix as an image centered on the unit baseline.
  image = axis.imshow(matrix, interpolation="nearest", cmap="coolwarm", vmin=0.5, vmax=2.0)
  # Attach the colorbar.
  figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Tuned scale")
  # Annotate every scale cell.
  for rowIndex in range(matrix.shape[0]):
    # Iterate over every class column.
    for columnIndex in range(matrix.shape[1]):
      # Resolve the cell value.
      value = matrix[rowIndex, columnIndex]
      # Place the cell annotation with a contrast-safe color.
      axis.text(columnIndex, rowIndex, "{:.2f}".format(value), ha="center", va="center",
                color="white" if (abs(value - 1.0) > 0.5) else "black", fontsize=9)
  # Configure the class tick positions and labels.
  axis.set_xticks(range(classCount))
  # Assign the real class tick labels.
  axis.set_xticklabels([classNames.get(index, "Class-{}".format(index)) for index in range(classCount)],
                       rotation=30, ha="right")
  # Configure the seed tick positions and labels.
  axis.set_yticks(range(matrix.shape[0]))
  # Assign the real seed-run tick labels.
  axis.set_yticklabels(seedNames)
  # Set the axis labels and title.
  axis.set_xlabel("Class")
  axis.set_ylabel("Seed Run")
  axis.set_title("Per-class tuned probability scales (1.00 = argmax baseline)")
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "ClassScaleHeatmap"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Class scale heatmap saved to " + str(outputDirectory))


# Define the function to plot the baseline-versus-tuned objective comparison.
def PlotMetricComparisonBars(baselineValues, tunedValues, metricName, outputDirectory, dpi, seedNames):
  r'''
  Render the grouped bars of the baseline and tuned objective per seed run.
  '''
  # Determine the number of compared seed runs.
  numSeeds = len(baselineValues)
  # Create the grouped bar figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.2 * numSeeds + 2.0), 5.0))
  # Resolve the bar positions.
  positions = numpy.arange(numSeeds)
  # Draw the baseline bars.
  axis.bar(positions - 0.2, baselineValues, width=0.4, label="Argmax baseline", color="#4C72B0")
  # Draw the tuned bars.
  axis.bar(positions + 0.2, tunedValues, width=0.4, label="Tuned thresholds", color="#DD8452")
  # Attach the value labels on top of every bar.
  for position, value in zip(positions - 0.2, baselineValues):
    # Place the baseline value label.
    axis.text(position, value + 0.01, "{:.3f}".format(value), ha="center", va="bottom", fontsize=8)
  # Attach the value labels on top of every tuned bar.
  for position, value in zip(positions + 0.2, tunedValues):
    # Place the tuned value label.
    axis.text(position, value + 0.01, "{:.3f}".format(value), ha="center", va="bottom", fontsize=8)
  # Configure the tick positions and labels.
  axis.set_xticks(positions)
  # Assign the real seed-run tick labels.
  axis.set_xticklabels(seedNames, rotation=30, ha="right")
  # Set the axis labels and title.
  axis.set_xlabel("Seed Run")
  axis.set_ylabel(metricName)
  axis.set_title("Baseline vs tuned {} on the target split".format(metricName))
  # Add the legend.
  axis.legend(loc="best")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "MetricComparisonBars"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Metric comparison bars saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the threshold optimization analysis script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Threshold Optimization Analysis")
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

  # Extract the target split used for the final evaluation.
  splitName = config.get("TargetSplit", "test")
  # Print the target split being used.
  fprint(f"Using split \"{splitName}\" for the threshold evaluation.")

  # Define the metric key to optimize and report.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the optimization.
  fprint("Using metric for the threshold optimization:", metricKey)

  # Extract the threshold analysis configuration section.
  thresholdConfig = config.get("ThresholdAnalysis", {})
  # Read the split used for tuning the per-class scales.
  tuningSplitName = str(thresholdConfig.get("TuningSplit", "val"))
  # Print the tuning split being used.
  fprint(f"Using split \"{tuningSplitName}\" for the scale tuning.")
  # Read the candidate scale grid of the coordinate ascent.
  candidateScales = [float(value) for value in thresholdConfig.get(
    "ScaleGrid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0])]
  # Print the candidate scale grid.
  fprint("Candidate scale grid:", candidateScales)
  # Read the number of coordinate-ascent passes.
  numPasses = int(thresholdConfig.get("CoordinateAscentPasses", 2))
  # Read the number of bootstrap resamples of the improvement distribution.
  numBootstrap = int(thresholdConfig.get("BootstrapSamples", 1000))
  # Read the shared bootstrap random seed.
  bootstrapSeed = int(thresholdConfig.get("BootstrapSeed", 42))
  # Read the significance level used for the confidence interval.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the figure resolution of the exported figures.
  figureDpi = int(thresholdConfig.get("Dpi", 720))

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
  # Define the output directory for the threshold analysis results.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / "ThresholdAnalysis"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)
  # Print the experiments directory being analyzed.
  fprint("Analyzing the experiment:", experimentsDirectory)

  # Initialize the list holding the per-seed comparison rows.
  comparisonRows = []
  # Initialize the list holding the per-seed per-class metric rows.
  classwiseRows = []
  # Initialize the list holding the per-seed scale rows.
  scaleRows = []
  # Initialize the dictionary holding the per-seed bootstrap distributions.
  bootstrapDistributions = {}
  # Initialize the list holding the per-seed tuned scale vectors.
  tunedScaleStack = []
  # Initialize the list of the analyzed seed names in order.
  seedNames = []
  # Initialize the resolved class names mapping (resolved after the first seed is loaded).
  classMapping = None
  # Iterate through each seed directory in sorted order for deterministic pairing.
  for seedDir in sorted(experimentsDirectory.iterdir()):
    # Skip entries that are not directories.
    if (not seedDir.is_dir()):
      # Continue to the next directory.
      continue
    # Skip directories that are not seed-run folders carrying the split folders.
    if ((not (seedDir / tuningSplitName.lower().capitalize()).is_dir())
        or (not (seedDir / splitName.lower().capitalize()).is_dir())):
      # Continue silently to the next directory (not a seed run folder).
      continue
    # Define the path to the tuning split predictions of the seed.
    tuningCsvPath = seedDir / tuningSplitName.lower().capitalize() / f"{tuningSplitName.lower().capitalize()}DetailedPredictions.csv"
    # Define the path to the target split predictions of the seed.
    targetCsvPath = seedDir / splitName.lower().capitalize() / f"{splitName.lower().capitalize()}DetailedPredictions.csv"
    # Skip the seed when the tuning predictions are unavailable.
    if (not tuningCsvPath.is_file()):
      # Print the skip reason.
      fprint(f"Skipping {seedDir.name}: the tuning predictions are missing at {tuningCsvPath}.")
      # Continue to the next seed directory.
      continue
    # Skip the seed when the target predictions are unavailable.
    if (not targetCsvPath.is_file()):
      # Print the skip reason.
      fprint(f"Skipping {seedDir.name}: the target predictions are missing at {targetCsvPath}.")
      # Continue to the next seed directory.
      continue
    # Print the current seed being processed.
    fprint("Processing seed directory:", seedDir)
    # Load the tuning split predictions.
    _, tuningLabels, tuningProbabilities = LoadDetailedPredictions(tuningCsvPath)
    # Load the target split predictions.
    _, targetLabels, targetProbabilities = LoadDetailedPredictions(targetCsvPath)
    # Resolve the number of classes from the probability matrix.
    numClasses = int(targetProbabilities.shape[1])
    # Resolve the real class names once from the dataset directory.
    if (classMapping is None):
      # Resolve the real class names of the label indexes.
      classMapping = ResolveClassNames(config.get("DataDir", "./data"), numClasses)
    # Resolve the unit baseline scales.
    baselineScales = numpy.ones(numClasses, dtype=numpy.float64)
    # Tune the per-class scales on the tuning split.
    tunedScales, tuningScore, sweepHistory = OptimizeClassScales(
      tuningLabels, tuningProbabilities, metricKey, candidateScales, numPasses)
    # Print the tuning outcome of the current seed.
    fprint(f"{seedDir.name}: tuning {metricKey} improved from "
           f"{ResolveMetricFunction(metricKey)(tuningLabels, ApplyClassScales(tuningProbabilities, baselineScales)):.6f} "
           f"to {tuningScore:.6f} (sweeps: {len(sweepHistory) - 1}).")
    # Evaluate the baseline labeling on the target split.
    targetBaselineLabels = ApplyClassScales(targetProbabilities, baselineScales)
    # Evaluate the tuned labeling on the target split.
    targetTunedLabels = ApplyClassScales(targetProbabilities, tunedScales)
    # Compute the baseline objective on the target split.
    targetBaselineScore = float(ResolveMetricFunction(metricKey)(targetLabels, targetBaselineLabels))
    # Compute the tuned objective on the target split.
    targetTunedScore = float(ResolveMetricFunction(metricKey)(targetLabels, targetTunedLabels))
    # Bootstrap the paired improvement distribution on the target split.
    deltaValues = ComputeBootstrapDeltaDistribution(
      targetLabels, targetProbabilities, baselineScales, tunedScales, metricKey, numBootstrap, bootstrapSeed)
    # Store the bootstrap distribution under the seed name.
    bootstrapDistributions[seedDir.name] = deltaValues.tolist()
    # Compute the confidence bounds of the improvement distribution.
    deltaLower = float(numpy.percentile(deltaValues, 100 * alphaLevel / 2)) if (deltaValues.size > 1) else (
        targetTunedScore - targetBaselineScore)
    # Compute the upper confidence bound of the improvement.
    deltaUpper = float(numpy.percentile(deltaValues, 100 * (1 - alphaLevel / 2))) if (deltaValues.size > 1) else (
        targetTunedScore - targetBaselineScore)
    # Append the per-seed comparison row.
    comparisonRows.append({
      "Seed"                : seedDir.name,
      "TuningMetricBaseline": float(ResolveMetricFunction(metricKey)(tuningLabels, ApplyClassScales(
        tuningProbabilities, baselineScales))),
      "TuningMetricTuned"   : float(tuningScore),
      "TargetMetricBaseline": targetBaselineScore,
      "TargetMetricTuned"   : targetTunedScore,
      "TargetDelta"         : targetTunedScore - targetBaselineScore,
      "DeltaCILower"        : deltaLower,
      "DeltaCIUpper"        : deltaUpper,
      "Significant"         : bool(deltaLower > 0.0),
    })
    # Compute the per-class baseline-versus-tuned metrics of the seed.
    seedClassRows = ComputeClasswiseMetrics(targetLabels, targetBaselineLabels, targetTunedLabels, numClasses,
                                            classMapping)
    # Attach the seed name to every per-class row.
    for classRow in seedClassRows:
      # Stamp the seed name onto the row.
      classRow["Seed"] = seedDir.name
    # Extend the per-class rows of the phase.
    classwiseRows.extend(seedClassRows)
    # Extend the per-seed scale rows.
    for classIndex in range(numClasses):
      # Append the tuned scale row of the current class.
      scaleRows.append({
        "Seed" : seedDir.name,
        "Class": classMapping.get(classIndex, "Class-{}".format(classIndex)),
        "Scale": float(tunedScales[classIndex]),
      })
    # Stack the tuned scale vector of the seed.
    tunedScaleStack.append(tunedScales.tolist())
    # Record the analyzed seed name.
    seedNames.append(seedDir.name)
    # Print the per-seed evaluation summary.
    fprint(f"{seedDir.name}: target {metricKey} baseline={targetBaselineScore:.6f}, tuned={targetTunedScore:.6f}, "
           f"delta={targetTunedScore - targetBaselineScore:+.6f}, "
           f"{100 * (1 - alphaLevel):.1f}% CI=[{deltaLower:+.6f}, {deltaUpper:+.6f}].")

  # Raise an informative error when no seed produced a complete evaluation.
  if (not comparisonRows):
    # Raise the empty-study failure.
    raise RuntimeError(
      f"No seed run of '{experimentsDirectory}' carries both the {tuningSplitName} and {splitName} detailed "
      "prediction tables. Run the main pipeline first.")
  # Print the number of analyzed seed runs.
  fprint("Analyzed seed runs:", seedNames)

  # Convert the comparison rows into a DataFrame.
  comparisonFrame = pandas.DataFrame(comparisonRows)
  # Export the per-seed comparison table.
  comparisonFrame.to_csv(outputDirectory / "ThresholdComparison.csv", index=False)
  # Convert the per-class rows into a DataFrame.
  classwiseFrame = pandas.DataFrame(classwiseRows)
  # Export the per-class comparison table.
  classwiseFrame.to_csv(outputDirectory / "ClasswiseMetrics.csv", index=False)
  # Convert the scale rows into a DataFrame.
  scaleFrame = pandas.DataFrame(scaleRows)
  # Export the per-seed per-class scale table.
  scaleFrame.to_csv(outputDirectory / "ThresholdScales.csv", index=False)
  # Assemble the per-seed bootstrap distributions in the canonical HMB plot record format
  # (one record per seed run mapping the metric key to its trials and mean).
  bootstrapRecords = [
    {
      "{} improvement".format(metricKey): {
        "Trials": bootstrapDistributions[seedName],
        "Mean"  : float(numpy.mean(bootstrapDistributions[seedName])) if (bootstrapDistributions[seedName]) else 0.0,
      },
    }
    for seedName in seedNames
  ]
  # Plot the statistical figures of the improvement distributions.
  PlotMetrics(
    data=bootstrapRecords,
    names=seedNames,
    metrics=["{} improvement".format(metricKey)],
    keyword="ThresholdImprovement",
    newFolderName=str(outputDirectory),
    storeInsideNewFolder=True,
    whichToPlot=["BoxPlots", "ViolinPlots", "Histograms", "RaincloudPlots"],
    xLabelAlignment="center",
    dpi=figureDpi,
  )
  # Plot the heatmap of the per-class tuned scales across the seeds.
  PlotClassScaleHeatmap(tunedScaleStack, numClasses, outputDirectory, figureDpi, classMapping, seedNames)
  # Plot the grouped bars of the baseline-versus-tuned objective.
  PlotMetricComparisonBars(
    comparisonFrame["TargetMetricBaseline"].tolist(),
    comparisonFrame["TargetMetricTuned"].tolist(),
    metricKey, outputDirectory, figureDpi, seedNames)

  # Aggregate the improvement across the seed runs.
  meanBaseline = float(numpy.mean(comparisonFrame["TargetMetricBaseline"].to_numpy()))
  # Aggregate the tuned objective across the seed runs.
  meanTuned = float(numpy.mean(comparisonFrame["TargetMetricTuned"].to_numpy()))
  # Aggregate the improvement across the seed runs.
  meanDelta = float(numpy.mean(comparisonFrame["TargetDelta"].to_numpy()))
  # Aggregate the standard deviation of the improvement.
  stdDelta = float(numpy.std(comparisonFrame["TargetDelta"].to_numpy(), ddof=1)) if (len(seedNames) > 1) else 0.0
  # Resolve the mean tuned scale profile across the seeds.
  meanScaleStack = numpy.mean(numpy.asarray(tunedScaleStack, dtype=numpy.float64), axis=0)
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"            : bestRecordIdx["ExperimentName"],
    "Objective"             : metricKey,
    "TargetSplit"           : splitName,
    "TuningSplit"           : tuningSplitName,
    "ClassNames"            : [classMapping.get(classIndex, "Class-{}".format(classIndex))
                               for classIndex in range(numClasses)],
    "CandidateScales"       : candidateScales,
    "CoordinateAscentPasses": numPasses,
    "BootstrapSamples"      : numBootstrap,
    "BootstrapSeed"         : bootstrapSeed,
    "Alpha"                 : alphaLevel,
    "Seeds"                 : seedNames,
    "MeanTargetBaseline"    : meanBaseline,
    "MeanTargetTuned"       : meanTuned,
    "MeanTargetDelta"       : meanDelta,
    "StdTargetDelta"        : stdDelta,
    "MeanPerClassScales"    : meanScaleStack.tolist(),
    "PerSeedResults"        : comparisonRows,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "ThresholdAnalysisSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the aggregated improvement summary.
  fprint(f"Aggregated target {metricKey}: baseline={meanBaseline:.6f}, tuned={meanTuned:.6f}, "
         f"delta={meanDelta:+.6f} +- {stdDelta:.6f} across {len(seedNames)} seed run(s).")
  # Print the completion message.
  fprint("Threshold optimization analysis complete. Results saved to " + str(outputDirectory))
