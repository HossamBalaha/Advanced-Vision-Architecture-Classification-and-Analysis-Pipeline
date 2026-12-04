# ==============================================================================
# PHASE 17 - ORDINAL AGREEMENT ANALYSIS.
# ==============================================================================
# Ordinal-aware agreement analysis for classification experiments whose class
# set carries a meaningful order (e.g. grading levels, severity scores, or
# staining intensities). Plain accuracy treats a one-step confusion and a
# maximal swap identically; this phase quantifies how far the residual errors
# sit from the diagonal:
#   1. The quadratic weighted kappa (partial credit for adjacent confusions,
#      maximal penalty for the most distant swap).
#   2. The linear weighted kappa and the unweighted Cohen kappa for reference.
#   3. The error-distance profile: the share of misclassifications that fall
#      exactly on the diagonal, one step away, or further, plus the mean
#      absolute ordinal distance of the errors.
#   4. An optional bootstrap confidence interval (percentile method) on every
#      kappa, resampling the confusion-matrix cells multinomially, so the
#      interval reflects the sample size behind the matrix.
#   5. A per-class ordinal drift table (which classes leak where, net upward
#      or downward), which localizes systematic direction bias.
# The phase reads every exported confusion-matrix CSV of the experiment grid
# (any "<Split>CM.csv" file under the run directories) and aggregates the
# metrics per experiment, per run, and across runs. Class order is taken from
# the sorted class names of the first discovered matrix, and the phase stays
# fully task-agnostic: it never assumes a particular dataset, class count, or
# class naming, and a single-class or degenerate matrix is reported as not
# estimable instead of raising.
# All knobs come from the optional OrdinalAgreement section of
# config.pytorch.yaml (every key defaults to a sensible value, so the section
# can be omitted entirely).

# Import the argparse module for command-line interface.
import argparse
# Import the itertools module for ordered iteration.
import itertools
# Import the json module for the summary serialization.
import json
# Import the operating system module for filesystem paths.
import os
# Import the pandas library for tabular outputs.
import pandas as pd
# Import the HMB initializations used by the pipeline phases.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the HMB console printer and configuration reader.
from HMB.Utils import fprint, ReadProjectConfig, NumpyEncoder
# Import the pathlib module for filesystem paths.
from pathlib import Path

# Define the module-level constants of the confusion-matrix discovery.
SplitCandidates = ("Test", "Val", "Train")
# Define the confusion-matrix file suffixes searched inside the run directories.
MatrixSuffixes = ("CM.csv", "ConfusionMatrix.csv")


# Define the function to read a confusion-matrix CSV with a leading label column.
def ReadConfusionMatrixCsv(matrixPath):
  # Read the CSV without assuming a header index column.
  frame = pd.read_csv(matrixPath)
  # Drop a leading label column when present (unnamed or named "class"/"label").
  firstColumn = str(frame.columns[0])
  if (firstColumn.startswith("Unnamed") or firstColumn.lower() in ("class", "label")):
    # Drop the label column before parsing the counts.
    frame = frame.drop(columns=[frame.columns[0]])
  # Parse every cell as an integer count.
  matrix = frame.to_numpy().astype(int)
  # Return the parsed square matrix.
  return matrix


# Define the function to compute the weight matrix of a kappa flavor.
def BuildWeightMatrix(numClasses, weighting):
  # Build the weight matrix according to the requested weighting scheme.
  weights = [[0.0] * numClasses for _ in range(numClasses)]
  # Iterate over every class index pair.
  for (i, j) in itertools.product(range(numClasses), repeat=2):
    # Compute the absolute ordinal distance of the pair.
    distance = abs(i - j)
    # Dispatch on the requested weighting scheme.
    if (weighting == "quadratic"):
      # Quadratic weight normalized by the maximal distance.
      weights[i][j] = (distance ** 2) / ((numClasses - 1) ** 2 if (numClasses > 1) else 1)
    elif (weighting == "linear"):
      # Linear weight normalized by the maximal distance.
      weights[i][j] = distance / ((numClasses - 1) if (numClasses > 1) else 1)
    elif (weighting == "identity"):
      # Identity weight: every disagreement counts equally (Cohen kappa).
      weights[i][j] = 1.0 if (distance > 0) else 0.0
    else:
      # Raise an error for an unknown weighting scheme.
      raise ValueError("Unknown weighting scheme: " + str(weighting))
  # Return the completed weight matrix.
  return weights


# Define the function to compute a weighted kappa from a confusion matrix.
def ComputeWeightedKappa(matrix, weighting="quadratic"):
  # Resolve the class count from the matrix shape.
  numClasses = len(matrix)
  # Guard against degenerate matrices that cannot define disagreement.
  if (numClasses < 2):
    # A single class admits no disagreement, so agreement is trivially perfect.
    return (1.0 if (numClasses == 1) else None)
  # Build the weight matrix of the requested scheme.
  weights = BuildWeightMatrix(numClasses, weighting)
  # Compute the total sample count of the matrix.
  total = int(sum(sum(row) for row in matrix))
  # Guard against an empty matrix.
  if (total <= 0):
    # No observations means no estimable agreement.
    return None
  # Compute the true-class marginal distribution.
  rowMarginal = [sum(matrix[i]) for i in range(numClasses)]
  # Compute the predicted-class marginal distribution.
  colMarginal = [sum(matrix[i][j] for i in range(numClasses)) for j in range(numClasses)]
  # Compute the observed weighted disagreement.
  observed = sum(weights[i][j] * matrix[i][j] for i in range(numClasses) for j in range(numClasses)) / total
  # Compute the chance-expected weighted disagreement.
  expected = sum(
    weights[i][j] * rowMarginal[i] * colMarginal[j] for i in range(numClasses) for j in range(numClasses)) / (
                 total ** 2)
  # Guard against a degenerate chance expectation.
  if (expected <= 0):
    # The weighting is zero on every attainable pair, so agreement is perfect.
    return 1.0
  # Compute and return the weighted kappa.
  return 1.0 - (observed / expected)


# Define the function to compute the ordinal error-distance profile of a matrix.
def ComputeErrorDistanceProfile(matrix):
  # Resolve the class count from the matrix shape.
  numClasses = len(matrix)
  # Initialize the error counters by ordinal distance.
  distanceCounts = {distance: 0 for distance in range(1, numClasses)}
  # Initialize the correct-prediction counter.
  correct = 0
  # Iterate over every class index pair.
  for (i, j) in itertools.product(range(numClasses), repeat=2):
    # Resolve the count of the current cell.
    count = int(matrix[i][j])
    # Skip empty cells.
    if (count == 0):
      # Continue with the next cell.
      continue
    # Classify the cell by its ordinal distance.
    if (i == j):
      # Accumulate the diagonal count.
      correct += count
    else:
      # Accumulate the off-diagonal count at its distance.
      distanceCounts[abs(i - j)] += count
  # Compute the total sample count.
  total = correct + sum(distanceCounts.values())
  # Compute the total error count.
  totalErrors = sum(distanceCounts.values())
  # Compute the share of errors at each ordinal distance.
  distanceShares = {
    ("ShareDistance" + str(distance)): (count / totalErrors if (totalErrors > 0) else 0.0)
    for (distance, count) in distanceCounts.items()
  }
  # Compute the mean absolute ordinal distance of the errors.
  meanDistance = (
    sum(distance * count for (distance, count) in distanceCounts.items()) / totalErrors
    if (totalErrors > 0) else 0.0
  )
  # Assemble the profile dictionary.
  profile = {
    "Total"            : total,
    "Correct"          : correct,
    "Errors"           : totalErrors,
    "Accuracy"         : (correct / total if (total > 0) else 0.0),
    "MeanErrorDistance": meanDistance,
    **distanceShares,
  }
  # Return the completed profile.
  return profile


# Define the function to compute the per-class ordinal drift of a matrix.
def ComputePerClassDrift(matrix):
  # Resolve the class count from the matrix shape.
  numClasses = len(matrix)
  # Initialize the drift records.
  records = []
  # Iterate over the true classes.
  for i in range(numClasses):
    # Compute the class support.
    support = sum(matrix[i])
    # Guard against an empty class.
    if (support == 0):
      # Record a not-estimable row and continue.
      records.append({"ClassIndex": i, "Support": 0, "NetDrift": None, "UpwardShare": None, "DownwardShare": None})
      # Continue with the next class.
      continue
    # Compute the upward and downward leakage shares.
    upward = sum(matrix[i][j] for j in range(i + 1, numClasses)) / support
    downward = sum(matrix[i][j] for j in range(0, i)) / support
    # Record the drift row.
    records.append({
      "ClassIndex"   : i,
      "Support"      : int(support),
      "NetDrift"     : upward - downward,
      "UpwardShare"  : upward,
      "DownwardShare": downward,
    })
  # Return the completed records.
  return records


# Define the function to resample a confusion matrix multinomially.
def ResampleMatrix(matrix, generator):
  # Import NumPy inside the function to keep the module import-light.
  import numpy
  # Flatten the matrix into the multinomial event vector.
  flat = numpy.asarray(matrix, dtype=float).flatten()
  # Resample the total count multinomially with the cell probabilities.
  draw = generator.multinomial(int(flat.sum()), (flat / flat.sum()))
  # Restore the matrix shape.
  return draw.reshape(numpy.asarray(matrix).shape).astype(int).tolist()


# Define the function to bootstrap the kappas of one confusion matrix.
def BootstrapKappas(matrix, numBootstrap=1000, seed=42, confidence=0.95):
  # Guard against a disabled bootstrap.
  if (numBootstrap <= 0):
    # Return an empty dictionary.
    return {}
  # Import NumPy inside the function to keep the module import-light.
  import numpy
  # Initialize the seeded generator.
  generator = numpy.random.default_rng(seed)
  # Initialize the sample containers per weighting scheme.
  samples = {"Quadratic": [], "Linear": [], "Identity": []}
  # Iterate over the bootstrap resamples.
  for _ in range(numBootstrap):
    # Resample the matrix multinomially.
    resampled = ResampleMatrix(matrix, generator)
    # Compute every kappa flavor on the resample.
    for (name, weighting) in (("Quadratic", "quadratic"), ("Linear", "linear"), ("Identity", "identity")):
      # Compute the kappa of the resample.
      value = ComputeWeightedKappa(resampled, weighting)
      # Accumulate the finite samples only.
      if (value is not None):
        # Append the sample.
        samples[name].append(value)
  # Compute the percentile interval bounds.
  alpha = (1.0 - confidence) / 2.0
  # Assemble the interval dictionary.
  intervals = {}
  # Iterate over the weighting schemes.
  for (name, values) in samples.items():
    # Guard against an empty sample set.
    if (not values):
      # Skip the scheme.
      continue
    # Sort the samples for the percentile computation.
    ordered = sorted(values)
    # Resolve the lower percentile index.
    lowerIndex = max(0, int(alpha * len(ordered)) - 1)
    # Resolve the upper percentile index.
    upperIndex = min(len(ordered) - 1, int((1.0 - alpha) * len(ordered)))
    # Record the interval.
    intervals[name] = {
      "Lower"  : ordered[lowerIndex],
      "Upper"  : ordered[upperIndex],
      "Samples": len(ordered),
    }
  # Return the completed intervals.
  return intervals


# Define the function to discover every confusion matrix of the experiment tree.
def DiscoverConfusionMatrices(resultsRoot, splitName):
  # Initialize the discovery records.
  records = []
  # Lowercase the split name for case-insensitive matching (configurations may
  # use "test" while the exported directories are named "Test").
  normalizedSplit = splitName.lower()
  # Iterate over the experiment directories in sorted order.
  for experimentDir in sorted(Path(resultsRoot).iterdir()):
    # Skip non-directories.
    if (not experimentDir.is_dir()):
      # Continue with the next entry.
      continue
    # Iterate over the run directories in sorted order.
    for runDir in sorted(experimentDir.iterdir()):
      # Skip non-directories.
      if (not runDir.is_dir()):
        # Continue with the next entry.
        continue
      # Resolve the split subdirectory case-insensitively.
      splitDir = next(
        (entry for entry in runDir.iterdir() if (entry.is_dir() and (entry.name.lower() == normalizedSplit))), None)
      # Skip the run when the split directory is absent.
      if (splitDir is None):
        # Continue with the next run.
        continue
      # Collect the confusion-matrix files of the split directory in sorted order.
      matrixFiles = sorted([
        entry for entry in splitDir.iterdir()
        if (entry.is_file() and (entry.name.lower() in {normalizedSplit + suffix.lower() for suffix in MatrixSuffixes}))
      ])
      # Take the first matching matrix file when present.
      if (matrixFiles):
        # Record the discovery.
        records.append({
          "ExperimentName": experimentDir.name,
          "RunName"       : runDir.name,
          "MatrixPath"    : str(matrixFiles[0]),
        })
  # Return the discovery records.
  return records


# Define the function to analyze one discovered confusion matrix.
def AnalyzeMatrix(record, classNames, numBootstrap, seed, confidence):
  # Read the confusion matrix from the CSV.
  matrix = ReadConfusionMatrixCsv(record["MatrixPath"])
  # Compute the kappa flavors of the original matrix.
  kappas = {
    "Quadratic": ComputeWeightedKappa(matrix, "quadratic"),
    "Linear"   : ComputeWeightedKappa(matrix, "linear"),
    "Identity" : ComputeWeightedKappa(matrix, "identity"),
  }
  # Compute the ordinal error-distance profile.
  profile = ComputeErrorDistanceProfile(matrix)
  # Compute the per-class ordinal drift.
  drift = ComputePerClassDrift(matrix)
  # Bootstrap the kappa intervals when requested.
  intervals = BootstrapKappas(matrix, numBootstrap=numBootstrap, seed=seed, confidence=confidence)
  # Assemble the analysis record.
  analysis = {
    **record,
    "NumClasses"    : len(matrix),
    "Kappas"        : kappas,
    "KappaIntervals": intervals,
    "ErrorProfile"  : profile,
    "PerClassDrift" : drift,
  }
  # Attach the resolved class names when available.
  if (classNames is not None):
    # Annotate the drift rows with the class names.
    for (row, name) in zip(analysis["PerClassDrift"], classNames):
      # Attach the human-readable class name.
      row["ClassName"] = name
  # Return the analysis record.
  return analysis


# Define the main entry point of the phase.
def Main():
  # Parse the command-line arguments.
  parser = argparse.ArgumentParser(description="Ordinal Agreement Analysis")
  # Add the configuration file argument.
  parser.add_argument("--config", type=str, default="config.pytorch.yaml",
                      help="Path to the YAML or JSON configuration file")
  # Resolve the parsed arguments.
  args = parser.parse_args()
  # Read the configuration file.
  config = ReadProjectConfig(args.config)
  # Extract the results root from the configuration.
  resultsRoot = Path(config.get("OutputDir", "Results")).parent
  # Extract the ordinal-agreement configuration section.
  ordinalConfig = config.get("OrdinalAgreement", {})
  # Resolve the analyzed split name.
  splitName = str(ordinalConfig.get("Split", config.get("TargetSplit", "test")))
  # Resolve the class-name override (an explicit ordered list).
  classNames = ordinalConfig.get("ClassNames", None)
  # Resolve the bootstrap sample count.
  numBootstrap = int(ordinalConfig.get("BootstrapSamples", 1000))
  # Resolve the bootstrap seed.
  seed = int(ordinalConfig.get("BootstrapSeed", 42))
  # Resolve the bootstrap confidence level.
  confidence = float(ordinalConfig.get("BootstrapConfidence", 0.95))
  # Print the resolved analysis grid.
  fprint("Ordinal agreement analysis: split \"{}\", bootstrap {} resamples (seed {}, confidence {:.2f}).".format(
    splitName, numBootstrap, seed, confidence))
  # Discover every confusion matrix of the experiment tree.
  records = DiscoverConfusionMatrices(resultsRoot, splitName)
  # Guard against an empty discovery.
  if (not records):
    # Raise an explicit error naming the searched root.
    raise FileNotFoundError(
      "No confusion matrices discovered under \"{}\" for split \"{}\".".format(resultsRoot, splitName))
  # Print the discovery count.
  fprint("Discovered {} confusion matrices.".format(len(records)))
  # Resolve the class names from the first matrix when not overridden.
  if (classNames is None):
    # Read the first matrix header to infer the ordered class names.
    firstFrame = pd.read_csv(records[0]["MatrixPath"])
    # Drop the label column when present.
    if (str(firstFrame.columns[0]).startswith("Unnamed") or str(firstFrame.columns[0]).lower() in ("class", "label")):
      # Drop the label column from the header.
      firstFrame = firstFrame.drop(columns=[firstFrame.columns[0]])
    # Take the column names as the ordered class list.
    classNames = list(firstFrame.columns)
  # Print the resolved class order.
  fprint("Class order: " + str(classNames))
  # Analyze every discovered matrix.
  analyses = [AnalyzeMatrix(record, classNames, numBootstrap, seed, confidence) for record in records]
  # Aggregate the kappas per experiment across the runs.
  experimentAggregates = {}
  # Iterate over the analyses grouped by experiment.
  for experimentName in sorted({analysis["ExperimentName"] for analysis in analyses}):
    # Collect the analyses of the current experiment.
    runs = [analysis for analysis in analyses if (analysis["ExperimentName"] == experimentName)]
    # Compute the mean of every kappa flavor across the runs.
    means = {
      flavor: (sum((run["Kappas"][flavor] or 0.0) for run in runs) / len(runs))
      for flavor in ("Quadratic", "Linear", "Identity")
    }
    # Compute the sample standard deviation of the quadratic kappa.
    squaredDeltas = [((run["Kappas"]["Quadratic"] or 0.0) - means["Quadratic"]) ** 2 for run in runs]
    # Guard the variance against a single run.
    stdDeviation = (sum(squaredDeltas) / (len(runs) - 1)) ** 0.5 if (len(runs) > 1) else 0.0
    # Record the aggregate.
    experimentAggregates[experimentName] = {
      "Runs"              : len(runs),
      "QuadraticKappaMean": means["Quadratic"],
      "QuadraticKappaStd" : stdDeviation,
      "LinearKappaMean"   : means["Linear"],
      "IdentityKappaMean" : means["Identity"],
    }
  # Define the output directory of the phase.
  outputDir = resultsRoot / "OrdinalAgreementAnalysis"
  # Create the output directory when missing.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Persist the per-run analysis records.
  with open(outputDir / "OrdinalAgreementRecords.json", "w") as jsonFile:
    # Dump the records with the NumPy-aware encoder.
    jsonFile.write(json.dumps(analyses, indent=4, cls=NumpyEncoder))
  # Persist the per-experiment aggregates.
  with open(outputDir / "OrdinalAgreementSummary.json", "w") as jsonFile:
    # Dump the aggregates with the NumPy-aware encoder.
    jsonFile.write(json.dumps(experimentAggregates, indent=4, cls=NumpyEncoder))
  # Flatten the per-run records into a CSV table.
  flatRows = []
  # Iterate over the analyses.
  for analysis in analyses:
    # Assemble the flat row of the run.
    flatRows.append({
      "ExperimentName"     : analysis["ExperimentName"],
      "RunName"            : analysis["RunName"],
      "QuadraticKappa"     : analysis["Kappas"]["Quadratic"],
      "LinearKappa"        : analysis["Kappas"]["Linear"],
      "IdentityKappa"      : analysis["Kappas"]["Identity"],
      "QuadraticKappaLower": (analysis["KappaIntervals"].get("Quadratic", {}).get("Lower")),
      "QuadraticKappaUpper": (analysis["KappaIntervals"].get("Quadratic", {}).get("Upper")),
      "Accuracy"           : analysis["ErrorProfile"]["Accuracy"],
      "Errors"             : analysis["ErrorProfile"]["Errors"],
      "MeanErrorDistance"  : analysis["ErrorProfile"]["MeanErrorDistance"],
    })
  # Persist the flat per-run table.
  pd.DataFrame(flatRows).to_csv(outputDir / "OrdinalAgreementPerRun.csv", index=False)
  # Persist the per-experiment aggregate table.
  pd.DataFrame([
    {"ExperimentName": name, **values} for (name, values) in experimentAggregates.items()
  ]).to_csv(outputDir / "OrdinalAgreementPerExperiment.csv", index=False)
  # Print the completion message.
  fprint("Ordinal agreement analysis complete. Artifacts saved to " + str(outputDir))
  # Return the analyses and aggregates.
  return (analyses, experimentAggregates)


# Execute the main entry point when run as a script.
if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the ordinal agreement analysis script.")
  # Ignore warnings and update the matplotlib settings for headless rendering.
  IgnoreWarnings()
  UpdateMatplotlibSettings()
  # Execute the phase.
  Main()
