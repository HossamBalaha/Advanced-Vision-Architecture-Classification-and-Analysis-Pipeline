# ==============================================================================
# PHASE 11 - MISCLASSIFICATION STABILITY ANALYSIS.
# ==============================================================================
# Failure analysis of the exported per-sample test predictions across the seed
# runs of the reference experiment (resolved exactly like the other analysis
# phases through RawResults.csv and the StatMetric key). The phase answers
# three questions on top of the existing detailed prediction tables:
#   1. WHERE the model errs - the per-class error rates with their cross-seed
#      mean and standard deviation, the mean confusion matrix across the
#      seeds, and the top confused class pairs.
#   2. HOW CONFIDENT the model is when it errs - the confidence (maximum
#      predicted probability) distributions of the correct versus the
#      incorrect samples, the overconfident-error rate above the configured
#      confidence threshold, and the confidence separation AUC (the
#      probability that a randomly chosen correct sample is more confident
#      than a randomly chosen misclassified one).
#   3. HOW STABLE the failures are across the seed runs - the per-sample error
#      counts across the aligned seeds (the persistent errors, the
#      fluctuating samples, and the stable-correct majority), the dominant
#      predicted class of every sample, and the error-stability curve.
# All knobs come from the optional ErrorStability section of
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
# Import the collections counter for the dominant predicted classes.
from collections import Counter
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


# Define the function to load the detailed prediction table of a split.
def LoadDetailedPredictions(csvPath):
  r'''
  Load the per-sample ground-truth labels, sample indexes, hard predictions,
  and predicted probability matrices from a detailed predictions CSV of the
  main pipeline.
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
  # Compute the hard predicted labels as the probability argmax.
  yPredArray = numpy.argmax(probabilitiesMatrix, axis=1)
  # Return the indexes, the labels, the predictions, and the probabilities.
  return indexArray, yTrueArray, yPredArray, probabilitiesMatrix


# Define the function to compute the per-seed confusion statistics.
def ComputeConfusionStatistics(yTrue, yPred, numClasses):
  r'''
  Compute the confusion matrix and the per-class error rates of one seed run.
  '''
  # Compute the confusion matrix of the seed run.
  confusionMatrix = sklearnMetrics.confusion_matrix(yTrue, yPred, labels=list(range(numClasses)))
  # Resolve the per-class support from the confusion matrix rows.
  classSupport = confusionMatrix.sum(axis=1)
  # Resolve the per-class error counts (support minus the diagonal).
  classErrors = classSupport - numpy.diag(confusionMatrix)
  # Resolve the per-class error rates with a safe division.
  classErrorRates = numpy.divide(classErrors, classSupport,
                                 out=numpy.zeros(numClasses, dtype=numpy.float64),
                                 where=(classSupport > 0))
  # Return the confusion matrix and the per-class error statistics.
  return confusionMatrix, classSupport, classErrors, classErrorRates


# Define the function to analyze the confidence behavior of a seed run.
def AnalyzeConfidenceBehavior(yTrue, yPred, probabilities, confidenceThreshold):
  r'''
  Compute the confidence statistics separating the correct and incorrect samples.
  '''
  # Resolve the maximum predicted probability of every sample.
  confidences = numpy.max(probabilities, axis=1)
  # Resolve the boolean correctness mask of every sample.
  correctnessMask = (yPred == yTrue)
  # Split the confidences of the correct samples.
  correctConfidences = confidences[correctnessMask]
  # Split the confidences of the misclassified samples.
  errorConfidences = confidences[~correctnessMask]
  # Resolve the mean confidence of the correct samples.
  meanCorrectConfidence = float(numpy.mean(correctConfidences)) if (correctConfidences.size > 0) else float("nan")
  # Resolve the mean confidence of the misclassified samples.
  meanErrorConfidence = float(numpy.mean(errorConfidences)) if (errorConfidences.size > 0) else float("nan")
  # Resolve the overconfident-error rate above the configured threshold.
  overconfidentRate = float(numpy.mean(errorConfidences >= confidenceThreshold)) if (errorConfidences.size > 0) \
    else float("nan")
  # Initialize the separation AUC as not applicable.
  separationAuc = float("nan")
  # Compute the separation AUC only when both groups are populated.
  if ((correctConfidences.size > 0) and (errorConfidences.size > 0)):
    # Attempt to compute the ranking AUC of the correctness indicator.
    try:
      # Compute the AUC separating correct from incorrect samples by confidence.
      separationAuc = float(sklearnMetrics.roc_auc_score(
        correctnessMask.astype(numpy.int64), confidences))
    # Catch degenerate ranking failures.
    except Exception:
      # Leave the separation AUC as not applicable.
      pass
  # Return the confidence statistics dictionary.
  return {
    "MeanConfidenceCorrect"  : meanCorrectConfidence,
    "MeanConfidenceErrors"   : meanErrorConfidence,
    "OverconfidentErrorRate" : overconfidentRate,
    "ConfidenceSeparationAuc": separationAuc,
  }


# Define the function to extract the top confused class pairs.
def ExtractTopConfusedPairs(meanConfusionMatrix, classSupport, topK, classNames):
  r'''
  Rank the off-diagonal confusion pairs of the mean confusion matrix.
  '''
  # Initialize the list holding the confused pair records.
  pairRecords = []
  # Iterate over every true-class row of the mean confusion matrix.
  for trueClass in range(meanConfusionMatrix.shape[0]):
    # Iterate over every predicted-class column of the row.
    for predictedClass in range(meanConfusionMatrix.shape[1]):
      # Skip the diagonal of the correctly predicted samples.
      if (trueClass == predictedClass):
        # Continue to the next pair.
        continue
      # Resolve the mean misclassification count of the pair.
      meanCount = float(meanConfusionMatrix[trueClass, predictedClass])
      # Skip the pairs that never occur on average.
      if (meanCount <= 0.0):
        # Continue to the next pair.
        continue
      # Resolve the mean support of the true class.
      support = float(classSupport[trueClass])
      # Append the confused pair record.
      pairRecords.append({
        "TrueClass": classNames.get(trueClass, "Class-{}".format(trueClass)),
        "PredClass": classNames.get(predictedClass, "Class-{}".format(predictedClass)),
        "MeanCount": meanCount,
        "MeanRate" : float(meanCount / support) if (support > 0) else 0.0,
      })
  # Sort the pair records by the mean count in descending order.
  pairRecords = sorted(pairRecords, key=lambda record: record["MeanCount"], reverse=True)
  # Return the top-K confused pairs.
  return pairRecords[:int(topK)]


# Define the function to build the cross-seed sample stability table.
def BuildSampleStabilityTable(seedBundles, classNames):
  r'''
  Align the per-seed predictions by the exported sample indexes and count the
  per-sample errors, the dominant predicted class, and the mean confidence.
  '''
  # Initialize the list holding the aligned per-seed bundles.
  alignedBundles = []
  # Resolve the reference index set of the first seed run.
  referenceIndexes = seedBundles[0]["Indexes"]
  # Validate that every seed run carries the identical sample index set.
  for bundle in seedBundles:
    # Compare the current index set against the reference index set.
    if (not numpy.array_equal(bundle["Indexes"], referenceIndexes)):
      # Return an empty table flagging the misaligned seeds.
      return None
    # Compare the current ground-truth labels against the first seed run.
    if (not numpy.array_equal(bundle["Labels"], seedBundles[0]["Labels"])):
      # Return an empty table flagging the differing test sets.
      return None
    # Keep the validated bundle for the aligned analysis.
    alignedBundles.append(bundle)
  # Resolve the number of aligned seed runs.
  numSeeds = len(alignedBundles)
  # Initialize the list holding the per-sample stability rows.
  stabilityRows = []
  # Iterate over every aligned sample position.
  for samplePosition in range(referenceIndexes.size):
    # Resolve the ground-truth label of the sample position.
    actualLabel = int(alignedBundles[0]["Labels"][samplePosition])
    # Collect the predicted labels of the sample across the seed runs.
    predictedLabels = [int(bundle["Predictions"][samplePosition]) for bundle in alignedBundles]
    # Collect the confidences of the sample across the seed runs.
    confidences = [float(bundle["Probabilities"][samplePosition].max()) for bundle in alignedBundles]
    # Count the errors of the sample across the seed runs.
    numErrors = sum(1 for predicted in predictedLabels if (predicted != actualLabel))
    # Resolve the dominant predicted class of the sample.
    dominantPrediction = Counter(predictedLabels).most_common(1)[0][0]
    # Resolve the mean confidence of the sample across the seed runs.
    meanConfidence = float(numpy.mean(confidences))
    # Resolve the stability status of the sample.
    stabilityStatus = "StableCorrect" if (numErrors == 0) else (
      "PersistentError" if (numErrors == numSeeds) else "Fluctuating")
    # Append the per-sample stability row.
    stabilityRows.append({
      "Index"         : int(referenceIndexes[samplePosition]),
      "Actual"        : classNames.get(actualLabel, "Class-{}".format(actualLabel)),
      "NumSeeds"      : int(numSeeds),
      "NumErrors"     : int(numErrors),
      "DominantPred"  : classNames.get(dominantPrediction, "Class-{}".format(dominantPrediction)),
      "MeanConfidence": meanConfidence,
      "Status"        : stabilityStatus,
    })
  # Return the per-sample stability rows.
  return stabilityRows


# Define the function to plot the per-class error rates across the seeds.
def PlotPerClassErrorRates(meanErrorRates, stdErrorRates, numClasses, outputDirectory, dpi, classNames):
  r'''
  Render the per-class mean error rates with their cross-seed error bars.
  '''
  # Create the per-class error-rate figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 0.9 * numClasses + 3.0), 5.0))
  # Resolve the class bar positions.
  positions = numpy.arange(numClasses)
  # Draw the mean error-rate bars with the standard-deviation whiskers.
  axis.bar(positions, meanErrorRates, yerr=stdErrorRates, capsize=4, color="#C44E52", alpha=0.85)
  # Attach the value labels on top of every bar.
  for position, value in zip(positions, meanErrorRates):
    # Place the mean error-rate label.
    axis.text(position, value + 0.01, "{:.3f}".format(value), ha="center", va="bottom", fontsize=8)
  # Configure the tick positions and labels.
  axis.set_xticks(positions)
  # Assign the real class tick labels.
  axis.set_xticklabels([classNames.get(index, "Class-{}".format(index)) for index in range(numClasses)],
                       rotation=30, ha="right")
  # Set the axis labels and title.
  axis.set_xlabel("Class")
  axis.set_ylabel("Error rate (mean across seeds)")
  axis.set_title("Per-class error rates across the seed runs (mean +- std)")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Clamp the y-axis to the unit interval.
  axis.set_ylim([0.0, 1.05])
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "PerClassErrorRates"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Per-class error-rate figure saved to " + str(outputDirectory))


# Define the function to plot the confidence distributions.
def PlotConfidenceDistributions(correctConfidences, errorConfidences, outputDirectory, dpi):
  r'''
  Render the overlapping confidence histograms of the correct and incorrect samples.
  '''
  # Create the confidence distribution figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.0))
  # Draw the histogram of the correct-sample confidences.
  axis.hist(correctConfidences, bins=30, range=(0.0, 1.0), alpha=0.65,
            color="#55A868", label="Correct predictions")
  # Draw the histogram of the misclassified-sample confidences.
  axis.hist(errorConfidences, bins=30, range=(0.0, 1.0), alpha=0.65,
            color="#C44E52", label="Misclassified samples")
  # Set the axis labels and title.
  axis.set_xlabel("Confidence (maximum predicted probability)")
  axis.set_ylabel("Sample count")
  axis.set_title("Confidence of correct vs misclassified samples (pooled across seeds)")
  # Add the legend.
  axis.legend(loc="upper left")
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "ConfidenceDistributions"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Confidence distribution figure saved to " + str(outputDirectory))


# Define the function to plot the mean confusion heatmap.
def PlotMeanConfusionHeatmap(meanConfusionMatrix, numClasses, outputDirectory, dpi, classNames):
  r'''
  Render the cross-seed mean confusion matrix as an annotated heatmap.
  '''
  # Create the confusion heatmap figure sized by the class count.
  figure, axis = plt.subplots(figsize=(1.1 * numClasses + 3.4, 1.1 * numClasses + 2.6))
  # Draw the mean confusion matrix as an image.
  image = axis.imshow(meanConfusionMatrix, interpolation="nearest", cmap="Blues")
  # Attach the colorbar.
  figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Mean sample count")
  # Annotate every confusion cell.
  for rowIndex in range(numClasses):
    # Iterate over every predicted-class column.
    for columnIndex in range(numClasses):
      # Resolve the cell value.
      value = float(meanConfusionMatrix[rowIndex, columnIndex])
      # Skip the annotation of empty cells to keep the figure readable.
      if (value <= 0.0):
        # Continue to the next cell.
        continue
      # Place the cell annotation with a contrast-safe color.
      axis.text(columnIndex, rowIndex, "{:.1f}".format(value), ha="center", va="center",
                color="white" if (value > meanConfusionMatrix.max() * 0.6) else "black", fontsize=8)
  # Configure the tick positions and labels.
  axis.set_xticks(range(numClasses))
  # Assign the real predicted-class tick labels.
  axis.set_xticklabels([classNames.get(index, "Class-{}".format(index)) for index in range(numClasses)],
                       rotation=30, ha="right")
  # Resolve the true-class tick positions.
  axis.set_yticks(range(numClasses))
  # Assign the real true-class tick labels.
  axis.set_yticklabels([classNames.get(index, "Class-{}".format(index)) for index in range(numClasses)])
  # Set the axis labels and title.
  axis.set_xlabel("Predicted class")
  axis.set_ylabel("True class")
  axis.set_title("Mean confusion matrix across the seed runs")
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "MeanConfusionHeatmap"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Mean confusion heatmap saved to " + str(outputDirectory))


# Define the function to plot the error-stability curve.
def PlotErrorStabilityCurve(errorCounts, numSeeds, outputDirectory, dpi):
  r'''
  Render the fraction of samples misclassified in at least k seed runs.
  '''
  # Convert the per-sample error counts into a NumPy array.
  countsArray = numpy.asarray(errorCounts, dtype=numpy.int64)
  # Initialize the list holding the survival fractions.
  survivalFractions = []
  # Iterate over every possible error-count threshold.
  for threshold in range(1, numSeeds + 1):
    # Resolve the fraction of samples misclassified in at least the threshold seeds.
    survivalFractions.append(float(numpy.mean(countsArray >= threshold)))
  # Create the stability curve figure.
  figure, axis = plt.subplots(figsize=(7.0, 5.0))
  # Draw the survival fractions against the error-count thresholds.
  axis.plot(list(range(1, numSeeds + 1)), survivalFractions, marker="o", lw=2.5, color="#8172B3")
  # Attach the value labels on top of every point.
  for threshold, fraction in zip(range(1, numSeeds + 1), survivalFractions):
    # Place the survival-fraction label.
    axis.text(threshold, fraction + 0.015, "{:.3f}".format(fraction), ha="center", va="bottom", fontsize=8)
  # Set the axis labels and title.
  axis.set_xlabel("Misclassified in at least k seed runs")
  axis.set_ylabel("Fraction of the test samples")
  axis.set_title("Error stability curve across the seed runs")
  # Configure the integer tick positions.
  axis.set_xticks(list(range(1, numSeeds + 1)))
  # Clamp the y-axis to the unit interval.
  axis.set_ylim([0.0, 1.05])
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "ErrorStabilityCurve"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Error stability curve saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the misclassification stability analysis script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Misclassification Stability Analysis")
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

  # Extract the split used for the failure analysis.
  splitName = config.get("TargetSplit", "test")
  # Print the split being analyzed.
  fprint(f"Using split \"{splitName}\" for the misclassification analysis.")

  # Define the metric key used for the reference-experiment ranking.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the ranking.
  fprint("Using metric for the reference experiment:", metricKey)

  # Extract the error-stability configuration section.
  stabilityConfig = config.get("ErrorStability", {})
  # Read the confidence threshold defining the overconfident errors.
  confidenceThreshold = float(stabilityConfig.get("ConfidenceThreshold", 0.9))
  # Read the number of reported top confused class pairs.
  topConfusedPairs = int(stabilityConfig.get("TopConfusedPairs", 10))
  # Read the figure resolution of the exported figures.
  figureDpi = int(stabilityConfig.get("Dpi", 720))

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
  # Define the output directory for the failure analysis results.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / "ErrorStabilityAnalysis"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)
  # Print the experiments directory being analyzed.
  fprint("Analyzing the experiment:", experimentsDirectory)

  # Initialize the list holding the per-seed prediction bundles.
  seedBundles = []
  # Initialize the list holding the per-seed confidence rows.
  confidenceRows = []
  # Initialize the list holding the per-seed per-class error rows.
  perClassRows = []
  # Initialize the list holding the analyzed seed names in order.
  seedNames = []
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
    sampleIndexes, yTrue, yPred, probabilities = LoadDetailedPredictions(targetCsvPath)
    # Store the prediction bundle of the seed for the stability analysis.
    seedBundles.append({
      "Name"         : seedDir.name,
      "Indexes"      : sampleIndexes,
      "Labels"       : yTrue,
      "Predictions"  : yPred,
      "Probabilities": probabilities,
    })
    # Record the analyzed seed name.
    seedNames.append(seedDir.name)

  # Raise an informative error when no seed run carries the target predictions.
  if (not seedBundles):
    # Raise the empty-study failure.
    raise RuntimeError(
      f"No seed run of '{experimentsDirectory}' carries the {splitName} detailed prediction tables. "
      "Run the main pipeline first.")

  # Resolve the number of classes across the analyzed seed runs.
  numClasses = int(max(bundle["Probabilities"].shape[1] for bundle in seedBundles))
  # Resolve the real class names of the label indexes from the dataset directory.
  classMapping = ResolveClassNames(config.get("DataDir", "./data"), numClasses)
  # Initialize the stack of the per-seed confusion matrices.
  confusionStack = []
  # Iterate over every analyzed seed bundle.
  for bundle in seedBundles:
    # Compute the confusion statistics of the seed run.
    confusionMatrix, classSupport, classErrors, classErrorRates = ComputeConfusionStatistics(
      bundle["Labels"], bundle["Predictions"], numClasses)
    # Stack the confusion matrix of the seed run.
    confusionStack.append(confusionMatrix)
    # Iterate over every class dimension of the seed run.
    for classIndex in range(numClasses):
      # Append the per-class error row of the current seed.
      perClassRows.append({
        "Seed"     : bundle["Name"],
        "Class"    : classMapping.get(classIndex, "Class-{}".format(classIndex)),
        "Support"  : int(classSupport[classIndex]),
        "Errors"   : int(classErrors[classIndex]),
        "ErrorRate": float(classErrorRates[classIndex]),
        "Recall"   : float(classSupport[classIndex] - classErrors[classIndex]) /
                     float(classSupport[classIndex]) if (classSupport[classIndex] > 0) else 0.0,
      })
    # Compute the confidence behavior of the seed run.
    confidenceStatistics = AnalyzeConfidenceBehavior(
      bundle["Labels"], bundle["Predictions"], bundle["Probabilities"], confidenceThreshold)
    # Stamp the seed name onto the confidence statistics.
    confidenceStatistics["Seed"] = bundle["Name"]
    # Append the confidence row of the seed run.
    confidenceRows.append(confidenceStatistics)
    # Print the confidence summary of the current seed.
    fprint(f"{bundle['Name']}: mean confidence correct={confidenceStatistics['MeanConfidenceCorrect']:.4f}, "
           f"errors={confidenceStatistics['MeanConfidenceErrors']:.4f}, "
           f"overconfident(>={confidenceThreshold:.2f})={confidenceStatistics['OverconfidentErrorRate']:.4f}, "
           f"separation AUC={confidenceStatistics['ConfidenceSeparationAuc']:.4f}.")

  # Compute the mean confusion matrix across the seed runs.
  meanConfusionMatrix = numpy.mean(numpy.stack(confusionStack, axis=0), axis=0)
  # Compute the mean per-class support across the seed runs.
  meanClassSupport = meanConfusionMatrix.sum(axis=1)
  # Convert the per-class rows into a DataFrame.
  perClassFrame = pandas.DataFrame(perClassRows)
  # Export the per-seed per-class error table.
  perClassFrame.to_csv(outputDirectory / "PerClassErrorRates.csv", index=False)
  # Convert the confidence rows into a DataFrame.
  confidenceFrame = pandas.DataFrame(confidenceRows)
  # Reorder the confidence columns with the seed name first.
  confidenceFrame = confidenceFrame[["Seed"] + [column for column in confidenceFrame.columns
                                                if (column != "Seed")]]
  # Export the per-seed confidence analysis table.
  confidenceFrame.to_csv(outputDirectory / "ConfidenceAnalysis.csv", index=False)
  # Extract the top confused class pairs of the mean confusion matrix.
  topPairs = ExtractTopConfusedPairs(meanConfusionMatrix, meanClassSupport, topConfusedPairs, classMapping)
  # Convert the top confused pairs into a DataFrame.
  topPairsFrame = pandas.DataFrame(topPairs)
  # Export the top confused class pairs table.
  topPairsFrame.to_csv(outputDirectory / "TopConfusedPairs.csv", index=False)
  # Print the top confused pairs summary.
  fprint("Top confused class pairs:",
         ", ".join("{}->{} ({:.1f} samples)".format(pair["TrueClass"], pair["PredClass"], pair["MeanCount"])
                   for pair in topPairs[:5]) if (topPairs) else "none.")

  # Build the cross-seed sample stability table when the seeds align.
  stabilityRows = BuildSampleStabilityTable(seedBundles, classMapping) if (len(seedBundles) > 1) else None
  # Handle the unaligned or single-seed case.
  if (stabilityRows is None):
    # Print the stability disclaimer.
    fprint("Cross-seed sample stability is unavailable: the seed runs do not share an identical "
           "aligned test set (or only one seed run was found). The per-seed analyses remain valid.")
    # Initialize the status fractions as unavailable.
    statusFractions = {}
    # Initialize the persistent-error count as unavailable.
    numPersistentErrors = 0
  else:
    # Convert the stability rows into a DataFrame.
    stabilityFrame = pandas.DataFrame(stabilityRows)
    # Export the per-sample stability table.
    stabilityFrame.to_csv(outputDirectory / "SampleStability.csv", index=False)
    # Resolve the stability status fractions.
    statusFractions = stabilityFrame["Status"].value_counts(normalize=True).to_dict()
    # Resolve the number of persistent errors.
    numPersistentErrors = int((stabilityFrame["Status"] == "PersistentError").sum())
    # Print the stability summary.
    fprint("Sample stability across {} seed run(s): {:.2%} stable-correct, {:.2%} persistent errors, "
           "{:.2%} fluctuating.".format(
      len(seedBundles),
      statusFractions.get("StableCorrect", 0.0),
      statusFractions.get("PersistentError", 0.0),
      statusFractions.get("Fluctuating", 0.0)))
    # Plot the error-stability curve of the aligned samples.
    PlotErrorStabilityCurve(
      stabilityFrame["NumErrors"].tolist(), len(seedBundles), outputDirectory, figureDpi)

  # Plot the per-class error rates across the seed runs.
  PlotPerClassErrorRates(
    perClassFrame.groupby("Class", sort=False)["ErrorRate"].mean().to_numpy(),
    perClassFrame.groupby("Class", sort=False)["ErrorRate"].std(ddof=1).fillna(0.0).to_numpy(),
    numClasses, outputDirectory, figureDpi, classMapping)
  # Plot the mean confusion heatmap across the seed runs.
  PlotMeanConfusionHeatmap(meanConfusionMatrix, numClasses, outputDirectory, figureDpi, classMapping)
  # Pool the confidences of the correct samples across the seed runs.
  pooledCorrectConfidences = numpy.concatenate([
    numpy.max(bundle["Probabilities"], axis=1)[bundle["Predictions"] == bundle["Labels"]] for bundle in seedBundles])
  # Pool the confidences of the misclassified samples across the seed runs.
  pooledErrorConfidences = numpy.concatenate([
    numpy.max(bundle["Probabilities"], axis=1)[bundle["Predictions"] != bundle["Labels"]] for bundle in seedBundles])
  # Plot the confidence distributions of the pooled samples.
  PlotConfidenceDistributions(pooledCorrectConfidences, pooledErrorConfidences, outputDirectory, figureDpi)

  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"           : bestRecordIdx["ExperimentName"],
    "TargetSplit"          : splitName,
    "ClassNames"           : [classMapping.get(classIndex, "Class-{}".format(classIndex))
                              for classIndex in range(numClasses)],
    "ConfidenceThreshold"  : confidenceThreshold,
    "TopConfusedPairsLimit": topConfusedPairs,
    "Seeds"                : seedNames,
    "MeanConfusionMatrix"  : meanConfusionMatrix.tolist(),
    "TopConfusedPairs"     : topPairs,
    "ConfidenceAnalysis"   : confidenceRows,
    "StatusFractions"      : {status: float(fraction) for status, fraction in statusFractions.items()},
    "NumPersistentErrors"  : numPersistentErrors,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "ErrorStabilitySummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the completion message.
  fprint("Misclassification stability analysis complete. Results saved to " + str(outputDirectory))
