# ==============================================================================
# PHASE 14 - DATASET CARTOGRAPHY AND LABEL-NOISE AUDIT.
# ==============================================================================
# Dataset-quality analysis of the exported per-sample prediction probabilities
# of the reference experiment (resolved exactly like the other analysis phases
# through RawResults.csv and the StatMetric key). The seed runs of the
# experiment form a deep ensemble over the identical aligned test set, which
# allows mapping every sample onto the cartography plane:
#   1. The X axis is the mean confidence across the seed runs.
#   2. The Y axis is the standard deviation of the confidence across the seeds.
# The plane is partitioned into the canonical learnability regions - the
# easy-to-learn region (high mean confidence, low spread), the hard-to-learn
# region (low mean confidence, low spread), the ambiguous region (high spread),
# and the borderline region in between. The phase additionally audits the
# dataset for suspected label noise: samples that the ensemble consistently
# and confidently predicts as a different class than the annotated label are
# exported as label-error candidates for manual review. All knobs come from the
# optional DatasetCartography section of config.pytorch.yaml (every key
# defaults to a sensible value, so the section can be omitted entirely).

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


# Define the function to classify a sample into its learnability region.
def ResolveCartographyRegion(meanConfidence, stdConfidence, highConfidence, lowConfidence, stdThreshold):
  r'''
  Resolve the learnability region of one sample of the cartography plane.
  '''
  # Flag the ambiguous region when the cross-seed spread is high.
  if (stdConfidence > stdThreshold):
    # Return the ambiguous region label.
    return "Ambiguous"
  # Flag the easy-to-learn region when the mean confidence is high.
  if (meanConfidence >= highConfidence):
    # Return the easy-to-learn region label.
    return "EasyToLearn"
  # Flag the hard-to-learn region when the mean confidence is low.
  if (meanConfidence <= lowConfidence):
    # Return the hard-to-learn region label.
    return "HardToLearn"
  # Return the borderline region label for the remaining samples.
  return "Borderline"


# Define the function to plot the cartography plane.
def PlotCartographyPlane(sampleFrame, highConfidence, lowConfidence, stdThreshold, outputDirectory, dpi):
  r'''
  Render the cartography plane of the mean-versus-std confidence landscape.
  '''
  # Define the region colors of the learnability regions.
  regionColors = {
    "EasyToLearn": "#55A868",
    "Borderline" : "#4C72B0",
    "HardToLearn": "#C44E52",
    "Ambiguous"  : "#CCB974",
  }
  # Create the cartography figure.
  figure, axis = plt.subplots(figsize=(8.0, 6.0))
  # Iterate over every learnability region in a stable order.
  for region in ["EasyToLearn", "Borderline", "HardToLearn", "Ambiguous"]:
    # Filter the samples of the current region.
    regionFrame = sampleFrame[sampleFrame["Region"] == region]
    # Skip the empty regions.
    if (regionFrame.empty):
      # Continue to the next region.
      continue
    # Draw the scatter of the samples of the region.
    axis.scatter(regionFrame["MeanConfidence"], regionFrame["StdConfidence"], s=14, alpha=0.7,
                 color=regionColors[region], label=region)
  # Draw the vertical boundaries of the confidence regions.
  axis.axvline(highConfidence, color="gray", linestyle="--", lw=1.0, alpha=0.7)
  # Draw the vertical boundaries of the confidence regions.
  axis.axvline(lowConfidence, color="gray", linestyle="--", lw=1.0, alpha=0.7)
  # Draw the horizontal boundary of the ambiguity region.
  axis.axhline(stdThreshold, color="gray", linestyle="--", lw=1.0, alpha=0.7)
  # Annotate the region boundaries.
  axis.text(highConfidence, 0.465, "HighConf={:.2f}".format(highConfidence), fontsize=8, color="gray")
  # Annotate the region boundaries.
  axis.text(lowConfidence, 0.465, "LowConf={:.2f}".format(lowConfidence), fontsize=8, color="gray")
  # Annotate the region boundaries.
  axis.text(0.02, stdThreshold + 0.005, "StdThreshold={:.2f}".format(stdThreshold), fontsize=8, color="gray")
  # Set the axis labels and title.
  axis.set_xlabel("Mean confidence across the seed runs")
  axis.set_ylabel("Standard deviation of the confidence across the seed runs")
  axis.set_title("Dataset cartography ({} samples)".format(len(sampleFrame)))
  # Clamp the axes to their meaningful ranges.
  axis.set_xlim([0.0, 1.0])
  # Clamp the axes to their meaningful ranges.
  axis.set_ylim([0.0, 0.5])
  # Add the region legend.
  axis.legend(loc="upper left", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "DatasetCartography"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Cartography plane saved to " + str(outputDirectory))


# Define the function to plot the per-class region distribution.
def PlotPerClassRegionDistribution(perClassRows, outputDirectory, dpi):
  r'''
  Render the stacked learnability-region distribution of every class.
  '''
  # Resolve the number of plotted classes.
  numClasses = len(perClassRows)
  # Guard against empty class profiles.
  if (numClasses == 0):
    # Print the empty-profile disclaimer.
    fprint("No per-class region distribution was collected. Skipping the per-class figure.")
    # Return without plotting.
    return
  # Define the region order and colors of the stacked bars.
  regions = ["EasyToLearn", "Borderline", "HardToLearn", "Ambiguous"]
  # Define the region order and colors of the stacked bars.
  regionColors = ["#55A868", "#4C72B0", "#C44E52", "#CCB974"]
  # Create the stacked bar figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * numClasses + 3.0), 5.2))
  # Resolve the class bar positions.
  positions = numpy.arange(numClasses)
  # Initialize the running bottom of the stacked bars.
  bottoms = numpy.zeros(numClasses, dtype=numpy.float64)
  # Iterate over every stacked region.
  for region, regionColor in zip(regions, regionColors):
    # Resolve the region fraction of every class.
    fractions = numpy.asarray([row["RegionFractions"].get(region, 0.0) for row in perClassRows])
    # Draw the stacked region bars of the classes.
    axis.bar(positions, fractions, bottom=bottoms, width=0.8, color=regionColor, alpha=0.9, label=region)
    # Advance the running bottom of the stacked bars.
    bottoms = bottoms + fractions
  # Configure the tick positions and labels.
  axis.set_xticks(positions)
  # Assign the real class tick labels.
  axis.set_xticklabels([row["Class"] for row in perClassRows], rotation=30, ha="right")
  # Set the axis labels and title.
  axis.set_xlabel("Class")
  axis.set_ylabel("Fraction of the samples")
  axis.set_title("Learnability-region distribution per class")
  # Add the region legend.
  axis.legend(loc="best", fontsize=8)
  # Clamp the y-axis to the unit interval.
  axis.set_ylim([0.0, 1.0])
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "PerClassRegions"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Per-class region distribution saved to " + str(outputDirectory))


# Define the function to plot the correctness-versus-confidence profile.
def PlotCorrectnessProfile(sampleFrame, numBins, outputDirectory, dpi):
  r'''
  Render the mean ensemble correctness per confidence bin (the reliability profile).
  '''
  # Resolve the confidence bin edges of the profile.
  binEdges = numpy.linspace(0.0, 1.0, int(numBins) + 1)
  # Digitize the mean confidences into the bins.
  binIndexes = numpy.digitize(sampleFrame["MeanConfidence"].to_numpy(), binEdges) - 1
  # Initialize the lists holding the bin statistics.
  binCenters, binCorrectness, binCounts = [], [], []
  # Iterate over every confidence bin.
  for binIndex in range(int(numBins)):
    # Resolve the mask of the samples inside the bin.
    binMask = (binIndexes == binIndex)
    # Skip the empty bins.
    if (binMask.sum() == 0):
      # Continue to the next bin.
      continue
    # Append the bin center.
    binCenters.append(0.5 * (binEdges[binIndex] + binEdges[binIndex + 1]))
    # Append the mean correctness of the bin.
    binCorrectness.append(float(sampleFrame.loc[binMask, "CorrectnessRate"].mean()))
    # Append the sample count of the bin.
    binCounts.append(int(binMask.sum()))
  # Create the reliability profile figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.2))
  # Draw the mean correctness bars of the confidence bins.
  axis.bar(binCenters, binCorrectness, width=(1.0 / int(numBins)) * 0.9, color="#4C72B0", alpha=0.85,
           edgecolor="black")
  # Draw the perfect-calibration reference diagonal.
  axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", lw=1.2, alpha=0.7, label="Perfect")
  # Annotate every bar with its sample count.
  for center, correctness, count in zip(binCenters, binCorrectness, binCounts):
    # Place the sample count annotation above the bar.
    axis.text(center, correctness + 0.02, "n={}".format(count), ha="center", va="bottom", fontsize=7)
  # Set the axis labels and title.
  axis.set_xlabel("Mean confidence across the seed runs (binned)")
  axis.set_ylabel("Mean ensemble correctness")
  axis.set_title("Correctness versus confidence profile")
  # Clamp the axes to their meaningful ranges.
  axis.set_xlim([0.0, 1.0])
  # Clamp the axes to their meaningful ranges.
  axis.set_ylim([0.0, 1.05])
  # Add the legend.
  axis.legend(loc="lower right")
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "CorrectnessProfile"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Correctness profile saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the dataset cartography and label-noise audit script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Dataset Cartography and Label-Noise Audit")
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

  # Extract the split used for the cartography analysis.
  splitName = config.get("TargetSplit", "test")
  # Print the split being analyzed.
  fprint(f"Using split \"{splitName}\" for the cartography analysis.")

  # Define the metric key used for the reference-experiment ranking.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the ranking.
  fprint("Using metric for the reference experiment:", metricKey)

  # Extract the dataset cartography configuration section.
  cartographyConfig = config.get("DatasetCartography", {})
  # Read the mean-confidence boundary of the easy-to-learn region.
  highConfidence = float(cartographyConfig.get("HighConfidence", 0.9))
  # Read the mean-confidence boundary of the hard-to-learn region.
  lowConfidence = float(cartographyConfig.get("LowConfidence", 0.5))
  # Read the confidence-spread boundary of the ambiguous region.
  stdThreshold = float(cartographyConfig.get("StdThreshold", 0.1))
  # Read the minimum seed agreement of the label-noise candidates.
  minAgreement = float(cartographyConfig.get("MinAgreement", 0.8))
  # Read the number of exported label-noise candidates.
  topCandidates = int(cartographyConfig.get("TopCandidates", 25))
  # Read the number of confidence bins of the correctness profile.
  numBins = int(cartographyConfig.get("ConfidenceBins", 10))
  # Read the figure resolution of the exported figures.
  figureDpi = int(cartographyConfig.get("Dpi", 720))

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
  # Define the output directory for the cartography results.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / "DatasetCartography"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)
  # Print the experiments directory being analyzed.
  fprint("Analyzing the experiment:", experimentsDirectory)

  # Initialize the list holding the per-seed prediction bundles.
  seedBundles = []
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

  # Raise an informative error when too few seed runs carry the predictions.
  if (len(seedBundles) < 2):
    # Raise the insufficient-ensemble failure.
    raise RuntimeError(
      f"The cartography analysis requires at least two seed runs carrying the {splitName} detailed "
      "prediction tables of '{experimentsDirectory}'. Found {len(seedBundles)}.")

  # Validate that every seed run carries the identical aligned sample set.
  referenceIndexes = seedBundles[0]["Indexes"]
  # Iterate over every analyzed seed bundle.
  for bundle in seedBundles:
    # Compare the current index set against the reference index set.
    if (not numpy.array_equal(bundle["Indexes"], referenceIndexes)):
      # Raise the misaligned-ensemble failure.
      raise RuntimeError("The seed runs do not share the identical aligned sample set. The cartography "
                         "analysis requires the aligned test set of the folder-based dataset layout.")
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

  # Compute the per-seed confidences of every sample.
  seedConfidences = numpy.max(ensembleProbabilities, axis=2)
  # Compute the per-sample mean confidence across the seed runs.
  meanConfidences = numpy.mean(seedConfidences, axis=0)
  # Compute the per-sample confidence spread across the seed runs.
  stdConfidences = numpy.std(seedConfidences, axis=0)
  # Compute the per-seed hard predictions of every sample.
  seedPredictions = numpy.argmax(ensembleProbabilities, axis=2)
  # Compute the per-sample ensemble correctness rate across the seeds.
  correctnessRates = numpy.mean(
    (seedPredictions == yTrueArray[numpy.newaxis, :]).astype(numpy.float64), axis=0)

  # Assemble the per-sample cartography rows.
  sampleRows = []
  # Iterate over every aligned sample position.
  for samplePosition in range(referenceIndexes.size):
    # Resolve the hard predictions of the sample across the seeds.
    predictions = seedPredictions[:, samplePosition].tolist()
    # Resolve the dominant predicted class of the sample.
    dominantPrediction, dominantCount = Counter(predictions).most_common(1)[0]
    # Resolve the agreement fraction of the dominant prediction.
    dominantAgreement = float(dominantCount) / float(len(predictions))
    # Resolve the learnability region of the sample.
    region = ResolveCartographyRegion(meanConfidences[samplePosition], stdConfidences[samplePosition],
                                      highConfidence, lowConfidence, stdThreshold)
    # Append the per-sample cartography row.
    sampleRows.append({
      "Index"            : int(referenceIndexes[samplePosition]),
      "Actual"           : int(yTrueArray[samplePosition]),
      "ClassName"        : classMapping.get(int(yTrueArray[samplePosition]),
                                            "Class-{}".format(yTrueArray[samplePosition])),
      "MeanConfidence"   : float(meanConfidences[samplePosition]),
      "StdConfidence"    : float(stdConfidences[samplePosition]),
      "CorrectnessRate"  : float(correctnessRates[samplePosition]),
      "DominantPred"     : classMapping.get(int(dominantPrediction), "Class-{}".format(dominantPrediction)),
      "DominantAgreement": dominantAgreement,
      "Region"           : region,
    })
  # Convert the per-sample rows into a DataFrame.
  sampleFrame = pandas.DataFrame(sampleRows)
  # Export the per-sample cartography table.
  sampleFrame.to_csv(outputDirectory / "SampleCartography.csv", index=False)

  # Collect the label-noise candidates: consistent confident disagreements.
  candidateRows = []
  # Iterate over every per-sample cartography row.
  for row in sampleRows:
    # Skip the rows agreeing with the annotated label.
    if (row["DominantPred"] == row["ClassName"]):
      # Continue to the next sample.
      continue
    # Skip the rows below the minimum seed agreement.
    if (row["DominantAgreement"] < minAgreement):
      # Continue to the next sample.
      continue
    # Skip the rows below the easy-region confidence boundary.
    if (row["MeanConfidence"] < highConfidence):
      # Continue to the next sample.
      continue
    # Append the label-noise candidate row.
    candidateRows.append(row)
  # Sort the candidates by the agreement-weighted confidence.
  candidateRows = sorted(candidateRows, key=lambda row: (row["DominantAgreement"] * row["MeanConfidence"]),
                         reverse=True)
  # Keep only the configured number of exported candidates.
  candidateRows = candidateRows[:topCandidates]
  # Convert the candidate rows into a DataFrame.
  candidateFrame = pandas.DataFrame(candidateRows)
  # Export the label-noise candidate table.
  candidateFrame.to_csv(outputDirectory / "LabelNoiseCandidates.csv", index=False)
  # Print the label-noise audit summary.
  fprint("Label-noise audit: {} candidate(s) exported (consistent disagreement >= {:.0%} at mean confidence "
         ">= {:.2f}).".format(len(candidateRows), minAgreement, highConfidence))

  # Assemble the per-class learnability profiles.
  perClassRows = []
  # Iterate over every distinct true class of the aligned set.
  for classIndex in sorted(numpy.unique(yTrueArray).tolist()):
    # Resolve the mask of the samples of the current class.
    classMask = sampleFrame["Actual"] == classIndex
    # Resolve the region fractions of the current class.
    regionFractions = sampleFrame.loc[classMask, "Region"].value_counts(normalize=True).to_dict()
    # Append the per-class profile row with the real class name.
    perClassRows.append({
      "Class"          : classMapping.get(classIndex, "Class-{}".format(classIndex)),
      "Support"        : int(classMask.sum()),
      "MeanConfidence" : float(sampleFrame.loc[classMask, "MeanConfidence"].mean()),
      "StdConfidence"  : float(sampleFrame.loc[classMask, "StdConfidence"].mean()),
      "MeanCorrectness": float(sampleFrame.loc[classMask, "CorrectnessRate"].mean()),
      "RegionFractions": {region: float(fraction) for region, fraction in regionFractions.items()},
    })
  # Convert the per-class rows into a DataFrame.
  perClassFrame = pandas.DataFrame(perClassRows)
  # Export the per-class learnability profile table.
  perClassFrame.to_csv(outputDirectory / "PerClassRegions.csv", index=False)

  # Plot the cartography plane of the samples.
  PlotCartographyPlane(sampleFrame, highConfidence, lowConfidence, stdThreshold, outputDirectory, figureDpi)
  # Plot the per-class learnability-region distribution.
  PlotPerClassRegionDistribution(perClassRows, outputDirectory, figureDpi)
  # Plot the correctness-versus-confidence profile.
  PlotCorrectnessProfile(sampleFrame, numBins, outputDirectory, figureDpi)

  # Resolve the region fractions of the whole dataset.
  regionFractions = sampleFrame["Region"].value_counts(normalize=True).to_dict()
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"             : bestRecordIdx["ExperimentName"],
    "TargetSplit"            : splitName,
    "ClassNames"             : [classMapping.get(classIndex, "Class-{}".format(classIndex))
                                for classIndex in range(numClasses)],
    "Seeds"                  : [bundle["Name"] for bundle in seedBundles],
    "NumSamples"             : int(referenceIndexes.size),
    "RegionBoundaries"       : {
      "HighConfidence": highConfidence,
      "LowConfidence" : lowConfidence,
      "StdThreshold"  : stdThreshold,
    },
    "RegionFractions"        : {region: float(fraction) for region, fraction in regionFractions.items()},
    "NumLabelNoiseCandidates": len(candidateRows),
    "LabelNoiseCandidates"   : candidateRows,
    "PerClassProfiles"       : perClassRows,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "DatasetCartographySummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the region summary.
  fprint("Region distribution: " + ", ".join("{}: {:.2%}".format(region, fraction)
                                             for region, fraction in regionFractions.items()))
  # Print the completion message.
  fprint("Dataset cartography and label-noise audit complete. Results saved to " + str(outputDirectory))
