# ==============================================================================
# PHASE 13 - UNCERTAINTY DECOMPOSITION ANALYSIS.
# ==============================================================================
# Deep-ensemble uncertainty decomposition of the exported per-sample prediction
# probabilities of the reference experiment (resolved exactly like the other
# analysis phases through RawResults.csv and the StatMetric key). The seed runs
# of the experiment form a deep ensemble over the identical aligned test set,
# which allows splitting the total predictive uncertainty of every sample into
# its two components:
#   1. ALEATORIC - the mean entropy of the individual seed distributions (the
#      irreducible data noise the ensemble members agree on).
#   2. EPISTEMIC - the mutual information between the seed members and the
#      label (the entropy of the averaged prediction minus the mean individual
#      entropy - the reducible model uncertainty that disappears when the
#      members agree).
# The phase reports the per-sample decomposition, the per-class profiles (the
# real dataset class names are used everywhere), the separation quality of the
# epistemic component against the ensemble errors, and the statistical plots of
# the uncertainty landscape. All knobs come from the optional
# UncertaintyDecomposition section of config.pytorch.yaml (every key defaults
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


# Define the function to compute the Shannon entropy of every probability row.
def ComputeRowEntropies(probabilities):
  r'''
  Compute the natural-logarithm Shannon entropy of every probability row.
  '''
  # Guard the logarithm with a positivity mask (0 log 0 contributes zero).
  positiveMask = (probabilities > 0.0)
  # Compute the per-row entropy contributions.
  entropyContributions = numpy.where(positiveMask,
                                     probabilities * numpy.log(numpy.where(positiveMask, probabilities, 1.0)), 0.0)
  # Sum the contributions of every row into the per-sample entropy.
  return -numpy.sum(entropyContributions, axis=1)


# Define the function to plot the aleatoric-versus-epistemic landscape.
def PlotUncertaintyScatter(aleatoricValues, epistemicValues, trueLabels, classNames, outputDirectory, dpi):
  r'''
  Render the aleatoric-versus-epistemic scatter of every sample colored by class.
  '''
  # Create the uncertainty scatter figure.
  figure, axis = plt.subplots(figsize=(8.0, 6.0))
  # Iterate over every distinct true class with a real class name.
  for classIndex in sorted(numpy.unique(trueLabels).tolist()):
    # Resolve the mask of the samples of the current class.
    classMask = (trueLabels == classIndex)
    # Draw the scatter of the samples of the current class.
    axis.scatter(aleatoricValues[classMask], epistemicValues[classMask], s=14, alpha=0.65,
                 label=classNames.get(classIndex, "Class-{}".format(classIndex)))
  # Set the axis labels and title.
  axis.set_xlabel("Aleatoric uncertainty (mean seed entropy, nats)")
  axis.set_ylabel("Epistemic uncertainty (mutual information, nats)")
  axis.set_title("Aleatoric vs epistemic uncertainty per sample")
  # Add the legend with the real class names.
  axis.legend(loc="best", fontsize=8, title="True class")
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "UncertaintyScatter"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Uncertainty scatter saved to " + str(outputDirectory))


# Define the function to plot the per-class uncertainty profiles.
def PlotPerClassUncertainty(perClassRows, outputDirectory, dpi):
  r'''
  Render the per-class mean aleatoric and epistemic uncertainty as grouped bars.
  '''
  # Resolve the number of plotted classes.
  numClasses = len(perClassRows)
  # Guard against empty class profiles.
  if (numClasses == 0):
    # Print the empty-profile disclaimer.
    fprint("No per-class uncertainty profile was collected. Skipping the per-class figure.")
    # Return without plotting.
    return
  # Create the per-class grouped bar figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * numClasses + 3.0), 5.2))
  # Resolve the class bar positions.
  positions = numpy.arange(numClasses)
  # Draw the mean aleatoric uncertainty bars.
  axis.bar(positions - 0.2, [row["MeanAleatoric"] for row in perClassRows], width=0.4,
           color="#4C72B0", alpha=0.9, label="Aleatoric")
  # Draw the mean epistemic uncertainty bars.
  axis.bar(positions + 0.2, [row["MeanEpistemic"] for row in perClassRows], width=0.4,
           color="#DD8452", alpha=0.9, label="Epistemic")
  # Configure the tick positions and labels.
  axis.set_xticks(positions)
  # Assign the real class tick labels.
  axis.set_xticklabels([row["Class"] for row in perClassRows], rotation=30, ha="right")
  # Set the axis labels and title.
  axis.set_xlabel("Class")
  axis.set_ylabel("Mean uncertainty (nats)")
  axis.set_title("Per-class uncertainty decomposition")
  # Add the legend.
  axis.legend(loc="best")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "PerClassUncertainty"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Per-class uncertainty figure saved to " + str(outputDirectory))


# Define the function to plot the pooled uncertainty histograms.
def PlotUncertaintyHistograms(aleatoricValues, epistemicValues, outputDirectory, dpi):
  r'''
  Render the overlapping histograms of the aleatoric and epistemic components.
  '''
  # Create the uncertainty histogram figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.0))
  # Draw the histogram of the aleatoric components.
  axis.hist(aleatoricValues, bins=40, alpha=0.65, color="#4C72B0", label="Aleatoric")
  # Draw the histogram of the epistemic components.
  axis.hist(epistemicValues, bins=40, alpha=0.65, color="#DD8452", label="Epistemic")
  # Set the axis labels and title.
  axis.set_xlabel("Uncertainty (nats)")
  axis.set_ylabel("Sample count")
  axis.set_title("Distribution of the uncertainty components")
  # Add the legend.
  axis.legend(loc="upper right")
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "UncertaintyHistograms"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Uncertainty histograms saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the uncertainty decomposition analysis script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Uncertainty Decomposition Analysis")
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

  # Extract the split used for the uncertainty analysis.
  splitName = config.get("TargetSplit", "test")
  # Print the split being analyzed.
  fprint(f"Using split \"{splitName}\" for the uncertainty analysis.")

  # Define the metric key used for the reference-experiment ranking.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the ranking.
  fprint("Using metric for the reference experiment:", metricKey)

  # Extract the uncertainty decomposition configuration section.
  uncertaintyConfig = config.get("UncertaintyDecomposition", {})
  # Read the number of exported most-uncertain samples.
  topUncertainSamples = int(uncertaintyConfig.get("TopUncertainSamples", 20))
  # Read the figure resolution of the exported figures.
  figureDpi = int(uncertaintyConfig.get("Dpi", 720))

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
  # Define the output directory for the uncertainty analysis results.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / "UncertaintyDecomposition"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)
  # Print the experiments directory being analyzed.
  fprint("Analyzing the experiment:", experimentsDirectory)

  # Initialize the list holding the per-seed prediction bundles.
  seedBundles = []
  # Initialize the list of the analyzed seed names in order.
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
    sampleIndexes, yTrue, probabilities = LoadDetailedPredictions(targetCsvPath)
    # Store the prediction bundle of the seed.
    seedBundles.append({
      "Name"         : seedDir.name,
      "Indexes"      : sampleIndexes,
      "Labels"       : yTrue,
      "Probabilities": probabilities,
    })
    # Record the analyzed seed name.
    seedNames.append(seedDir.name)

  # Raise an informative error when no seed run carries the target predictions.
  if (len(seedBundles) < 2):
    # Raise the insufficient-ensemble failure.
    raise RuntimeError(
      f"The uncertainty decomposition requires at least two seed runs carrying the {splitName} detailed "
      "prediction tables of '{experimentsDirectory}'. Found {len(seedBundles)}.")

  # Validate that every seed run carries the identical aligned sample set.
  referenceIndexes = seedBundles[0]["Indexes"]
  # Iterate over every analyzed seed bundle.
  for bundle in seedBundles:
    # Compare the current index set against the reference index set.
    if (not numpy.array_equal(bundle["Indexes"], referenceIndexes)):
      # Raise the misaligned-ensemble failure.
      raise RuntimeError("The seed runs do not share the identical aligned sample set. The uncertainty "
                         "decomposition requires the aligned test set of the folder-based dataset layout.")
    # Compare the current ground-truth labels against the first seed run.
    if (not numpy.array_equal(bundle["Labels"], seedBundles[0]["Labels"])):
      # Raise the differing-labels failure.
      raise RuntimeError("The seed runs carry differing ground-truth labels on the aligned sample set.")

  # Resolve the aligned ground-truth labels of the ensemble.
  yTrueArray = seedBundles[0]["Labels"]
  # Stack the per-seed probability matrices into the ensemble tensor.
  ensembleProbabilities = numpy.stack([bundle["Probabilities"] for bundle in seedBundles], axis=0)
  # Resolve the number of classes from the probability tensor.
  numClasses = int(ensembleProbabilities.shape[2])
  # Resolve the real class names of the label indexes.
  classMapping = ResolveClassNames(config.get("DataDir", "./data"), numClasses)

  # Compute the ensemble-mean prediction of every sample.
  meanProbabilities = numpy.mean(ensembleProbabilities, axis=0)
  # Compute the total predictive uncertainty of every sample.
  totalUncertainty = ComputeRowEntropies(meanProbabilities)
  # Compute the per-seed entropies of every sample.
  seedEntropies = ComputeRowEntropies(ensembleProbabilities.reshape(-1, numClasses)).reshape(
    len(seedBundles), -1)
  # Compute the aleatoric component of every sample (the mean seed entropy).
  aleatoricUncertainty = numpy.mean(seedEntropies, axis=0)
  # Compute the epistemic component of every sample (the mutual information).
  epistemicUncertainty = totalUncertainty - aleatoricUncertainty
  # Compute the per-sample mean maximum probability (the ensemble confidence).
  meanConfidence = numpy.mean(numpy.max(ensembleProbabilities, axis=2), axis=0)
  # Compute the per-sample hard predictions of every seed run.
  seedPredictions = numpy.argmax(ensembleProbabilities, axis=2)
  # Compute the per-sample ensemble error rate across the seed runs.
  errorRates = numpy.mean((seedPredictions != yTrueArray[numpy.newaxis, :]).astype(numpy.float64), axis=0)
  # Compute the per-sample ensemble disagreement rate.
  disagreementRates = numpy.mean(
    (seedPredictions != numpy.argmax(meanProbabilities, axis=1)[numpy.newaxis, :]).astype(numpy.float64), axis=0)

  # Assemble the per-sample decomposition rows.
  sampleRows = []
  # Iterate over every aligned sample position.
  for samplePosition in range(referenceIndexes.size):
    # Append the per-sample decomposition row.
    sampleRows.append({
      "Index"         : int(referenceIndexes[samplePosition]),
      "Actual"        : int(yTrueArray[samplePosition]),
      "ClassName"     : classMapping.get(int(yTrueArray[samplePosition]),
                                         "Class-{}".format(yTrueArray[samplePosition])),
      "Total"         : float(totalUncertainty[samplePosition]),
      "Aleatoric"     : float(aleatoricUncertainty[samplePosition]),
      "Epistemic"     : float(epistemicUncertainty[samplePosition]),
      "MeanConfidence": float(meanConfidence[samplePosition]),
      "ErrorRate"     : float(errorRates[samplePosition]),
      "Disagreement"  : float(disagreementRates[samplePosition]),
    })
  # Convert the per-sample rows into a DataFrame.
  sampleFrame = pandas.DataFrame(sampleRows)
  # Export the per-sample decomposition table.
  sampleFrame.to_csv(outputDirectory / "SampleUncertainty.csv", index=False)

  # Assemble the per-class uncertainty profiles.
  perClassRows = []
  # Iterate over every distinct true class of the aligned set.
  for classIndex in sorted(numpy.unique(yTrueArray).tolist()):
    # Resolve the mask of the samples of the current class.
    classMask = (yTrueArray == classIndex)
    # Append the per-class profile row with the real class name.
    perClassRows.append({
      "Class"        : classMapping.get(classIndex, "Class-{}".format(classIndex)),
      "Support"      : int(classMask.sum()),
      "MeanTotal"    : float(numpy.mean(totalUncertainty[classMask])),
      "MeanAleatoric": float(numpy.mean(aleatoricUncertainty[classMask])),
      "MeanEpistemic": float(numpy.mean(epistemicUncertainty[classMask])),
      "MeanErrorRate": float(numpy.mean(errorRates[classMask])),
    })
  # Convert the per-class rows into a DataFrame.
  perClassFrame = pandas.DataFrame(perClassRows)
  # Export the per-class uncertainty profile table.
  perClassFrame.to_csv(outputDirectory / "PerClassUncertainty.csv", index=False)

  # Compute the separation AUC of the epistemic component against the ensemble errors.
  errorIndicator = (errorRates > 0.0).astype(numpy.int64)
  # Initialize the epistemic separation AUC as not applicable.
  epistemicAuc = float("nan")
  # Compute the separation AUC only when both groups are populated.
  if ((numpy.unique(errorIndicator).size == 2)):
    # Attempt to compute the ranking AUC of the error indicator.
    try:
      # Compute the AUC separating erroneous from correct samples by epistemic uncertainty.
      epistemicAuc = float(sklearnMetrics.roc_auc_score(errorIndicator, epistemicUncertainty))
    # Catch degenerate ranking failures.
    except Exception:
      # Leave the separation AUC as not applicable.
      pass
  # Compute the correlation between the epistemic component and the error rate.
  epistemicErrorCorrelation = float(numpy.corrcoef(epistemicUncertainty, errorRates)[0, 1]) \
    if (numpy.std(errorRates) > 0.0) else float("nan")

  # Resolve the most epistemically uncertain samples.
  topUncertainOrder = numpy.argsort(epistemicUncertainty)[::-1][:topUncertainSamples]
  # Resolve the most-uncertain sample rows with the real class names.
  topUncertainRows = [sampleRows[position] for position in topUncertainOrder]

  # Plot the aleatoric-versus-epistemic landscape.
  PlotUncertaintyScatter(aleatoricUncertainty, epistemicUncertainty, yTrueArray, classMapping,
                         outputDirectory, figureDpi)
  # Plot the per-class uncertainty profiles.
  PlotPerClassUncertainty(perClassRows, outputDirectory, figureDpi)
  # Plot the pooled uncertainty histograms.
  PlotUncertaintyHistograms(aleatoricUncertainty, epistemicUncertainty, outputDirectory, figureDpi)

  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"               : bestRecordIdx["ExperimentName"],
    "TargetSplit"              : splitName,
    "ClassNames"               : [classMapping.get(classIndex, "Class-{}".format(classIndex))
                                  for classIndex in range(numClasses)],
    "Seeds"                    : seedNames,
    "NumSamples"               : int(referenceIndexes.size),
    "MeanTotal"                : float(numpy.mean(totalUncertainty)),
    "MeanAleatoric"            : float(numpy.mean(aleatoricUncertainty)),
    "MeanEpistemic"            : float(numpy.mean(epistemicUncertainty)),
    "EpistemicSeparationAuc"   : epistemicAuc,
    "EpistemicErrorCorrelation": epistemicErrorCorrelation,
    "PerClassProfiles"         : perClassRows,
    "TopEpistemicSamples"      : topUncertainRows,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "UncertaintyDecompositionSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the aggregated decomposition summary.
  fprint("Aggregated uncertainty across {} seed run(s): mean total={:.6f} nats, aleatoric={:.6f} nats, "
         "epistemic={:.6f} nats; epistemic separation AUC={:.4f}.".format(
    len(seedBundles), numpy.mean(totalUncertainty), numpy.mean(aleatoricUncertainty),
    numpy.mean(epistemicUncertainty), epistemicAuc))
  # Print the completion message.
  fprint("Uncertainty decomposition analysis complete. Results saved to " + str(outputDirectory))
