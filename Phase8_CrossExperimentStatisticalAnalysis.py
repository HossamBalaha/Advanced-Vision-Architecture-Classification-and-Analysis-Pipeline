# Import the argument parsing module.
import argparse
# Import the JSON module.
import json
# Import the Path class for filesystem operations.
from pathlib import Path

# Import the numpy library.
import numpy
# Import the pandas library.
import pandas
# Import the pandas library with an alias.
import pandas as pd
# Import the warning and matplotlib initialization helpers.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the plotting helper for statistical analysis.
from HMB.StatisticalAnalysisHelper import PlotMetrics
# Import the utility functions for printing and reading configurations.
from HMB.Utils import fprint, ReadProjectConfig
# Import the scipy stats module.
from scipy import stats
# Import the sklearn metrics module with an alias.
from sklearn import metrics as sklearnMetrics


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


# Define the function to load per-sample predictions for a single seed directory.
def LoadSeedPredictions(seedDir, splitName, predictionFileName=None):
  r'''
  Load per-sample true and predicted labels from a seed directory.
  '''
  # Define the candidate split folder names in priority order.
  splitFolders = [splitName.lower().capitalize(), splitName.lower(), splitName.upper()]
  # Define the candidate prediction filenames in priority order.
  candidateNames = [predictionFileName] if (predictionFileName is not None) else [
    "TestDetailedPredictions.csv", "TestPredictions.csv", "Predictions.csv", "TestResults.csv", "Predictions.npz",
    "TestPredictions.npz",
  ]
  # Define the accepted column names for the ground-truth labels.
  trueColumns = ["Actual", "TrueLabel", "TrueClassName", "TrueClass", "yTrue", "True", "Label", "Target"]
  # Define the accepted column names for the predicted labels.
  predColumns = ["Pred", "PredictedLabel", "PredictedClassName", "PredictedClass", "yPred", "Predicted", "Prediction"]
  # Iterate through the candidate split folders.
  for folderName in splitFolders:
    # Build the path to the current split folder.
    splitDir = Path(seedDir) / folderName
    # Skip the folder when it does not exist.
    if (not splitDir.is_dir()):
      # Continue to the next candidate folder.
      continue
    # Iterate through the candidate prediction filenames.
    for fileName in candidateNames:
      # Build the path to the current prediction file.
      predictionPath = splitDir / fileName
      # Skip the file when it does not exist.
      if (not predictionPath.is_file()):
        # Continue to the next candidate filename.
        continue
      # Handle numpy archive prediction files.
      if (predictionPath.suffix.lower() == ".npz"):
        # Open the numpy archive for reading.
        with numpy.load(predictionPath, allow_pickle=True) as archive:
          # Extract the true labels using the first matching key.
          yTrue = next((archive[k] for k in trueColumns if (k in archive)), None)
          # Extract the predicted labels using the first matching key.
          yPred = next((archive[k] for k in predColumns if (k in archive)), None)
        # Return the arrays when both label vectors were located.
        if ((yTrue is not None) and (yPred is not None)):
          # Return the flattened label arrays and the source path.
          return numpy.ravel(yTrue), numpy.ravel(yPred), predictionPath
        # Continue searching when the archive lacks the required keys.
        continue
      # Attempt to read the tabular prediction file.
      try:
        # Read the prediction table into a DataFrame.
        predictionsFrame = pandas.read_csv(predictionPath)
      # Catch any parsing failure and continue searching.
      except Exception:
        # Continue to the next candidate filename.
        continue
      # Locate the first matching ground-truth column.
      trueColumn = next((c for c in trueColumns if (c in predictionsFrame.columns)), None)
      # Locate the first matching predicted-label column.
      predColumn = next((c for c in predColumns if (c in predictionsFrame.columns)), None)
      # Return the arrays when both columns were located.
      if ((trueColumn is not None) and (predColumn is not None)):
        # Return the label arrays and the source path.
        return (
          predictionsFrame[trueColumn].to_numpy(),
          predictionsFrame[predColumn].to_numpy(),
          predictionPath,
        )
  # Return None when no usable prediction file was found.
  return None


# Define the function to compute a bootstrap distribution of a metric.
def ComputeBootstrapDistribution(yTrue, yPred, metricKey, numSamples, randomSeed):
  r'''
  Compute a bootstrap distribution of the requested metric using shared resampling indices.
  '''
  # Resolve the scoring function for the requested metric.
  scoreFunction = ResolveMetricFunction(metricKey)
  # Convert the true labels into a numpy array.
  yTrueArray = numpy.asarray(yTrue)
  # Convert the predicted labels into a numpy array.
  yPredArray = numpy.asarray(yPred)
  # Determine the number of available samples.
  numObservations = int(yTrueArray.shape[0])
  # Initialize the random generator with the shared seed to guarantee pairing across seeds.
  rng = numpy.random.default_rng(randomSeed)
  # Preallocate the array holding the bootstrap metric values.
  bootstrapValues = numpy.full(numSamples, numpy.nan, dtype=numpy.float64)
  # Iterate over the requested number of bootstrap resamples.
  for sampleIndex in range(numSamples):
    # Draw sample indices with replacement from the test set.
    resampleIndices = rng.integers(0, numObservations, size=numObservations)
    # Attempt to score the current resample.
    try:
      # Compute the metric on the resampled labels.
      bootstrapValues[sampleIndex] = float(scoreFunction(yTrueArray[resampleIndices], yPredArray[resampleIndices]))
    # Catch scoring failures caused by degenerate resamples.
    except Exception:
      # Leave the current entry as NaN to be filtered later.
      continue
  # Return only the finite bootstrap values.
  return bootstrapValues[numpy.isfinite(bootstrapValues)]


# Define the function to aggregate metrics from multiple seeds.
def AggregateMetricsFromSeeds(
    experimentsDirectory,
    metricKey,
    splitName="test",
    useBootstrap=True,
    numBootstrap=1000,
    bootstrapSeed=42,
    predictionFileName=None,
):
  r'''
  Aggregate metrics from multiple seed directories using bootstrapping when predictions are available.
  '''
  # Initialize the dictionary to store aggregated metrics.
  aggregatedMetrics = {}
  # Convert the experiments directory to a Path object.
  experimentsPath = Path(experimentsDirectory)
  # Print the experiments directory being processed.
  fprint("Aggregating metrics from experiments directory:", experimentsPath)
  # Iterate through each seed directory in sorted order for deterministic pairing.
  for seedDir in sorted(experimentsPath.iterdir()):
    # Skip entries that are not directories.
    if (not seedDir.is_dir()):
      # Continue to the next directory.
      continue
    # Print the current seed directory being processed.
    fprint("Processing seed directory:", seedDir)
    # Extract the seed name from the directory name.
    seedName = seedDir.name
    # Attempt to load per-sample predictions when bootstrapping is enabled.
    predictionBundle = LoadSeedPredictions(seedDir, splitName, predictionFileName) if (useBootstrap) else None
    # Handle the case where per-sample predictions are available.
    if (predictionBundle is not None):
      # Unpack the true labels, predicted labels, and source path.
      yTrue, yPred, predictionPath = predictionBundle
      # Print the prediction source being bootstrapped.
      fprint(f"Bootstrapping {numBootstrap} resamples from: {predictionPath}")
      # Compute the bootstrap distribution using the shared random seed.
      bootstrapValues = ComputeBootstrapDistribution(yTrue, yPred, metricKey, numBootstrap, bootstrapSeed)
      # Store the distribution when at least two valid resamples were produced.
      if (bootstrapValues.size >= 2):
        # Assign the bootstrap distribution to the seed entry.
        aggregatedMetrics[seedName] = bootstrapValues.tolist()
        # Continue to the next seed directory.
        continue
      # Print a warning when the bootstrap distribution is unusable.
      fprint("Bootstrap distribution unusable. Falling back to the reported metric value.")
    # Define the path to the evaluation metrics JSON file.
    metricsFilePath = seedDir / splitName.lower().capitalize() / f"{splitName.lower().capitalize()}EvaluationMetrics.json"
    # Print the path being searched for the metrics file.
    fprint("Looking for metrics file at:", metricsFilePath)
    # Check if the metrics file exists.
    if (not metricsFilePath.exists()):
      # Print a message indicating the file was not found.
      fprint("Metrics file not found. Skipping this seed directory.")
      # Continue to the next directory.
      continue
    # Open the metrics file for reading.
    with open(metricsFilePath, "r") as jsonFile:
      # Load the JSON data.
      metricsData = json.load(jsonFile)
    # Print a notice that per-sample predictions are required for significance testing.
    fprint("Per-sample predictions not found. Only the single reported metric value will be used.")
    # Store the single reported metric value for the seed.
    aggregatedMetrics[seedName] = [float(metricsData.get(metricKey, 0.0))]
  # Return the aggregated metrics dictionary.
  return aggregatedMetrics


# Define the function to apply the Holm correction to a list of p-values.
def ApplyHolmCorrection(pValues):
  r'''
  Apply the Holm-Bonferroni step-down correction to a sequence of p-values.
  '''
  # Convert the input p-values into a numpy array.
  pArray = numpy.asarray(pValues, dtype=numpy.float64)
  # Determine the number of hypotheses being tested.
  numTests = int(pArray.size)
  # Return an empty array when no hypotheses are present.
  if (numTests == 0):
    # Return the empty array unchanged.
    return pArray
  # Obtain the ordering of the p-values in ascending order.
  sortOrder = numpy.argsort(pArray)
  # Preallocate the array holding the adjusted p-values.
  adjustedSorted = numpy.empty(numTests, dtype=numpy.float64)
  # Initialize the running maximum required by the step-down procedure.
  runningMax = 0.0
  # Iterate over the sorted p-values.
  for rank, originalIndex in enumerate(sortOrder):
    # Compute the Holm-adjusted value for the current rank.
    candidate = (numTests - rank) * pArray[originalIndex]
    # Update the running maximum to enforce monotonicity.
    runningMax = max(runningMax, candidate)
    # Store the clipped adjusted p-value.
    adjustedSorted[rank] = min(1.0, runningMax)
  # Preallocate the array holding the adjusted p-values in original order.
  adjustedOriginal = numpy.empty(numTests, dtype=numpy.float64)
  # Restore the original ordering of the adjusted p-values.
  adjustedOriginal[sortOrder] = adjustedSorted
  # Return the adjusted p-values.
  return adjustedOriginal


# Define the function to perform statistical analysis and plotting.
def PerformStatisticalAnalysis(aggregatedMetrics, outputDirectory, metricName, alpha=0.05):
  r'''
  Perform statistical analysis and generate plots for the aggregated metrics.
  '''
  # Print a message indicating the start of statistical analysis.
  fprint("Performing statistical analysis for " + metricName + ".")
  # Convert the output directory to a Path object.
  outputPath = Path(outputDirectory)
  # Create the output directory if it does not exist.
  outputPath.mkdir(parents=True, exist_ok=True)
  # Convert the aggregated metrics to a pandas DataFrame.
  metricsDataFrame = pandas.DataFrame(dict([(k, pandas.Series(v)) for k, v in aggregatedMetrics.items()]))
  # Print the metrics DataFrame for debugging.
  fprint("Metrics DataFrame:\n", metricsDataFrame)
  # Extract the seed names from the aggregated metrics.
  seedNames = list(aggregatedMetrics.keys())
  # Print the seed names.
  fprint("Seed names:", seedNames)
  # Initialize the list holding the per-seed descriptive statistics.
  descriptiveRows = []
  # Iterate through each seed to compute descriptive statistics.
  for seedName in seedNames:
    # Convert the seed values into a numpy array.
    seedValues = numpy.asarray(aggregatedMetrics[seedName], dtype=numpy.float64)
    # Compute the arithmetic mean of the seed values.
    meanValue = float(numpy.mean(seedValues))
    # Compute the sample standard deviation when replicates are available.
    stdValue = float(numpy.std(seedValues, ddof=1)) if (seedValues.size > 1) else 0.0
    # Compute the lower confidence bound from the bootstrap percentiles.
    lowerBound = float(numpy.percentile(seedValues, 100 * alpha / 2)) if (seedValues.size > 1) else meanValue
    # Compute the upper confidence bound from the bootstrap percentiles.
    upperBound = float(numpy.percentile(seedValues, 100 * (1 - alpha / 2))) if (seedValues.size > 1) else meanValue
    # Append the descriptive statistics row using CamelCase keys.
    descriptiveRows.append({
      "Seed"      : seedName,
      "NumSamples": int(seedValues.size),
      "Mean"      : meanValue,
      "Std"       : stdValue,
      "CILower"   : lowerBound,
      "CIUpper"   : upperBound,
    })
    # Print the descriptive summary for the current seed.
    fprint(
      f"{seedName}: n={seedValues.size} | Mean={meanValue:.6f} | Std={stdValue:.6f} | "
      f"{100 * (1 - alpha):.1f}% CI=[{lowerBound:.6f}, {upperBound:.6f}]"
    )
  # Convert the descriptive statistics into a DataFrame.
  descriptiveFrame = pandas.DataFrame(descriptiveRows)
  # Export the descriptive statistics to a CSV file.
  descriptiveFrame.to_csv(outputPath / "DescriptiveStatistics.csv", index=False)

  # Format the aggregated metrics into the dictionary structure expected by the plotting helper.
  plotData = [
    {metricName: {"Trials": aggregatedMetrics[seedName]}}
    for seedName in seedNames
  ]

  fprint("Generating statistical plots for the aggregated metrics.")
  fprint("Output directory for plots:", outputPath)

  # Call the HMB PlotMetrics helper to generate statistical plots.
  PlotMetrics(
    data=plotData,
    names=seedNames,
    metrics=[metricName],
    storeInsideNewFolder=True,
    newFolderName=str(outputPath),
    whichToPlot=["BoxPlots", "ViolinPlots", "Histograms", "ScatterPlots", "LinePlots", "RaincloudPlots"],
    xLabelAlignment="center",
  )

  # Print a message indicating the start of pairwise comparisons.
  fprint("Performing pairwise comparisons between the first seed and all other seeds.")
  # Initialize the list holding the pairwise comparison results.
  comparisonRows = []
  # Check if there are at least two seeds to compare.
  if (len(seedNames) >= 2):
    # Extract the metric values for the reference seed group.
    group1 = numpy.asarray(aggregatedMetrics[seedNames[0]], dtype=numpy.float64)
    # Iterate through the remaining seeds starting from the second one.
    for i in range(1, len(seedNames)):
      # Extract the metric values for the current seed group.
      group2 = numpy.asarray(aggregatedMetrics[seedNames[i]], dtype=numpy.float64)
      # Check if both groups have at least two samples for a valid test.
      if ((group1.size < 2) or (group2.size < 2)):
        # Print a warning message about insufficient samples.
        fprint(
          "Skipping test for " + seedNames[0] + " vs " + seedNames[i] + ": insufficient samples (n1="
          + str(group1.size) + ", n2=" + str(group2.size) + "). "
                                                            "Enable bootstrapping or provide multiple runs per seed to obtain replicates."
        )
        # Continue to the next seed comparison.
        continue
      # Determine whether the two distributions are paired by construction.
      isPaired = bool(group1.size == group2.size)
      # Compute the mean difference between the two groups.
      meanDiff = float(numpy.mean(group1) - numpy.mean(group2))
      # Handle the paired bootstrap comparison.
      if (isPaired):
        # Compute the element-wise differences between the paired resamples.
        differences = group1 - group2
        # Perform the paired t-test on the bootstrap resamples.
        tStat, pValue = stats.ttest_rel(group1, group2)
        # Compute the standard deviation of the paired differences.
        stdDiff = float(numpy.std(differences, ddof=1))
        # Compute the paired Cohen's d effect size.
        cohensD = float(meanDiff / stdDiff) if (stdDiff > 0) else 0.0
        # Compute the lower confidence bound of the paired difference.
        diffLower = float(numpy.percentile(differences, 100 * alpha / 2))
        # Compute the upper confidence bound of the paired difference.
        diffUpper = float(numpy.percentile(differences, 100 * (1 - alpha / 2)))
        # Record the test name for reporting.
        testName = "PairedTTest"
      # Handle the unpaired comparison between independent groups.
      else:
        # Perform Welch's independent t-test between the two groups.
        tStat, pValue = stats.ttest_ind(group1, group2, equal_var=False)
        # Compute the sample variance for the first group.
        var1 = float(numpy.var(group1, ddof=1))
        # Compute the sample variance for the second group.
        var2 = float(numpy.var(group2, ddof=1))
        # Compute the pooled standard deviation using the sample sizes.
        pooledStd = float(numpy.sqrt(
          ((group1.size - 1) * var1 + (group2.size - 1) * var2) / (group1.size + group2.size - 2)
        ))
        # Compute the independent Cohen's d effect size.
        cohensD = float(meanDiff / pooledStd) if (pooledStd > 0) else 0.0
        # Set the difference bounds to NaN for unpaired comparisons.
        diffLower, diffUpper = float("nan"), float("nan")
        # Record the test name for reporting.
        testName = "WelchTTest"
      # Append the comparison row using CamelCase keys.
      comparisonRows.append({
        "Reference"  : seedNames[0],
        "Comparison" : seedNames[i],
        "Test"       : testName,
        "MeanDiff"   : meanDiff,
        "DiffCILower": diffLower,
        "DiffCIUpper": diffUpper,
        "TStatistic" : float(tStat),
        "PValue"     : float(pValue),
        "CohensD"    : cohensD,
      })
    # Apply the Holm correction when at least one comparison was performed.
    if (len(comparisonRows) > 0):
      # Compute the Holm-adjusted p-values across all comparisons.
      adjustedPValues = ApplyHolmCorrection([row["PValue"] for row in comparisonRows])
      # Iterate through the comparison rows to attach the adjusted results.
      for rowIndex, row in enumerate(comparisonRows):
        # Store the Holm-adjusted p-value.
        row["PValueHolm"] = float(adjustedPValues[rowIndex])
        # Store the significance flag based on the adjusted p-value.
        row["Significant"] = bool(adjustedPValues[rowIndex] < alpha)
        # Extract the reference name for formatting.
        referenceName = row["Reference"]
        # Extract the comparison name for formatting.
        comparisonName = row["Comparison"]
        # Extract the test name for formatting.
        testName = row["Test"]
        # Extract the mean difference for formatting.
        meanDiff = row["MeanDiff"]
        # Extract the p-value for formatting.
        pValue = row["PValue"]
        # Extract the Holm-adjusted p-value for formatting.
        pHolm = row["PValueHolm"]
        # Extract the Cohen's d value for formatting.
        cohensD = row["CohensD"]
        # Extract the significance flag for formatting.
        isSignificant = row["Significant"]
        # Print the statistical results for the current comparison.
        fprint(
          "Comparison: " + referenceName + " vs " + comparisonName
          + " | " + testName
          + " | MeanDiff: " + f"{meanDiff:.6f}"
          + " | p-value: " + f"{pValue:.6g}"
          + " | p-Holm: " + f"{pHolm:.6g}"
          + " | Cohen's d: " + f"{cohensD:.4f}"
          + " | Significant: " + str(isSignificant)
        )
      # Convert the comparison results into a DataFrame.
      comparisonFrame = pandas.DataFrame(comparisonRows)
      # Export the comparison results to a CSV file.
      comparisonFrame.to_csv(outputPath / "PairwiseComparisons.csv", index=False)
      # Export the comparison results to a JSON file.
      with open(outputPath / "PairwiseComparisons.json", "w") as jsonFile:
        # Serialize the comparison rows with indentation.
        json.dump(comparisonRows, jsonFile, indent=2)
  # Print the completion message.
  fprint("Statistical analysis complete. Results saved to " + str(outputPath))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the cross-experiment statistical analysis script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Cross-Experiment Statistical Analysis")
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

  # Extract the split name used for the statistical analysis.
  splitName = config.get("TargetSplit", "test")
  # Print the split name being used.
  fprint(f"Using split \"{splitName}\" for statistical analysis.")

  # Read the bootstrap configuration flags.
  useBootstrap = bool(config.get("CrossStatBootstrap", True))
  # Read the number of bootstrap resamples.
  numBootstrap = int(config.get("CrossStatBootstrapSamples", 1000))
  # Read the shared bootstrap random seed.
  bootstrapSeed = int(config.get("CrossStatBootstrapSeed", 42))
  # Read the significance level used for testing.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the optional explicit prediction filename.
  predictionFileName = config.get("CrossStatPredictionFile", None)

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
  # Define the metric key to analyze.
  metricKey = config.get("StatMetric", "Weighted Accuracy")
  # Print the metric being used for analysis.
  fprint("Using metric for statistical analysis:", metricKey)
  # Select the reference record using the requested metric when available.
  rankingMetric = metricKey if (metricKey in splitRecords.columns) else "Weighted Accuracy"
  # Find the index of the best record based on the ranking metric.
  bestRecordIdx = splitRecords.loc[splitRecords[rankingMetric].idxmax()]

  # Define the output directory for the statistical analysis results.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / "StatisticalAnalysis"
  # Define the base experiments directory containing seed folders.
  experimentsDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"]
  # Print the experiments directory being aggregated.
  fprint("Aggregating metrics from experiments directory:", experimentsDirectory)

  # Aggregate the metrics from all seed directories.
  aggregatedMetrics = AggregateMetricsFromSeeds(
    experimentsDirectory,
    metricKey,
    splitName=splitName,
    useBootstrap=useBootstrap,
    numBootstrap=numBootstrap,
    bootstrapSeed=bootstrapSeed,
    predictionFileName=predictionFileName,
  )
  # Print the sample count aggregated per seed.
  fprint("Aggregated sample counts:", {k: len(v) for k, v in aggregatedMetrics.items()})

  # Perform the statistical analysis and generate plots.
  PerformStatisticalAnalysis(aggregatedMetrics, outputDirectory, metricKey, alpha=alphaLevel)
