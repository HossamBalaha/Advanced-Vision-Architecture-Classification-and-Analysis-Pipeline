# ==============================================================================
# ALTERNATIVE PHASE 1 - MODEL-ZOO INDIVIDUAL EXPERIMENTS (TOP-K SELECTION).
# ==============================================================================
# An alternative-approach study standing outside the numbered analysis sequence
# (Phase1 to Phase11): every configured architecture (the existing ModelName
# list or the optional ModelZoo.Models override) runs as its own complete
# individual experiment
# through the main pipeline (Phase1) under the identical shared protocol (same
# data split, same optimizer, same loss, same seed, and the same hyperparameters
# - no model plays the baseline of another model). Each model owns its complete
# artifact bundle: checkpoint, training curves, the full per-split
# interpretation set of the main pipeline (confusion matrix, ROC curves,
# classification report, metrics JSON, and detailed predictions) plus the
# probability-level extras (per-class probabilities, reliability diagrams,
# precision-recall curves, score distributions, misclassified samples, and the
# bootstrap ranking metrics), its own ExecutionLog.log, and its own resource
# profile. The study then ranks the models by the configured probability-derived
# test metric (ModelZoo.SelectionMetric), resolves the top-K members
# (ModelZoo.TopK), and runs the pairwise McNemar significance tests between all
# models. The study is fully self-contained: every helper it needs (the study
# folders, the dual console-file logging, the statistical machinery, the unified
# interpretation exporter, the resource monitor, and the probability-level
# figures) is defined inside this file, and every setting is read from
# config.pytorch.yaml exactly like the other phases - the command line carries
# only the optional --config path, and the model list, the shared seed, the
# ranking metric, the top-K, and the resource-monitoring toggle come from the
# ModelZoo and ResourceMonitoring sections.

# Import the argparse module for command-line interface.
import argparse
# Import the copy module for deep-copying configuration echoes.
import copy
# Import the csv module for writing confusion-matrix tables.
import csv
# Import the json module for metrics serialization.
import json
# Import the logging module for the dual console-file study logger.
import logging
# Import the matplotlib module and select the non-interactive backend.
import matplotlib
# Import NumPy for numerical array operations.
import numpy as np
# Import the operating system module for filesystem operations.
import os
# Import the pandas library for ranking and prediction tables.
import pandas as pd
# Import the pickle module for evaluation-state persistence.
import pickle
# Import the system module for the console logging stream.
import sys
# Import the threading module for the background resource sampler.
import threading
# Import the time module for phase timing.
import time
# Import PyTorch for model rebuilds and deterministic inference.
import torch
# Import the datetime module for study-folder timestamps.
from datetime import datetime
# Import the Path class for cross-platform filesystem paths.
from pathlib import Path
# Import the typing utilities for the persistence helper signatures.
from typing import Any, Union

matplotlib.use("Agg")
# Import the plotting interface under its canonical alias.
import matplotlib.pyplot as plt
# Import the SciPy statistics module for McNemar's exact and chi-square tests.
from scipy import stats as scipyStats
# Import the scikit-learn metric helpers used by the evaluation bundle.
from sklearn.metrics import (
  accuracy_score,
  average_precision_score,
  classification_report,
  confusion_matrix,
  f1_score,
  roc_auc_score,
)
# Import the tqdm progress bar for the inference loops.
from tqdm import tqdm
# Import the yaml module for the per-model configuration echoes.
import yaml
# Import the HMB initializations used by the pipeline phases.
from HMB.Initializations import IgnoreWarnings, SeedEverything, UpdateMatplotlibSettings
# Import the HMB performance metrics and figures used by the interpretation exporter.
from HMB.PerformanceMetrics import CalculatePerformanceMetrics, PlotConfusionMatrix, PlotROCAUCCurve
# Import the HMB model loaders used for the inference rebuilds.
from HMB.PyTorchHelper import LoadModel, LoadPyTorchDict
# Import the HMB console printer, NumPy-aware JSON encoder, and configuration reader.
from HMB.Utils import fprint, NumpyEncoder, ReadProjectConfig
# Import the reusable main-pipeline pieces (zero duplicated training logic).
from Phase1_PyTorchPretrainedViTPipeline import (
  AdaptModelInputChannels,
  BuildViTModel,
  PyTorchFolderBasedDataPipeline,
  RunCompletePipeline,
)


# ==============================================================================
# GENERIC JSON, NUMPY, AND PICKLE PERSISTENCE HELPERS.
# ==============================================================================


def DumpJsonFile(filePath: Union[str, Path], data: Any, indent: int = 2, ensureAscii: bool = False) -> None:
  """
  Write a JSON-serializable object to disk.

  Parameters:
    filePath (str or pathlib.Path): Destination JSON file path.
    data (object): JSON-serializable payload.
    indent (int): Pretty-print indentation level.
    ensureAscii (bool): Whether to escape non-ASCII characters.

  Returns:
    None
  """
  # Resolve the destination file path for cross-platform robustness.
  resolvedPath = Path(filePath)
  # Ensure the parent directory of the destination exists.
  resolvedPath.parent.mkdir(parents=True, exist_ok=True)
  # Serialize the payload to an indented JSON file.
  with resolvedPath.open("w", encoding="utf-8") as handle:
    # Write the payload with the requested indentation.
    json.dump(data, handle, indent=indent, ensure_ascii=ensureAscii)


def ReadJsonFile(filePath: Union[str, Path]) -> Any:
  """
  Read a JSON file from disk.

  Parameters:
    filePath (str or pathlib.Path): Source JSON file path.

  Returns:
    object: Deserialized JSON payload.
  """
  # Resolve the source file path for cross-platform robustness.
  resolvedPath = Path(filePath)
  # Open and parse the JSON file from disk.
  with resolvedPath.open("r", encoding="utf-8") as handle:
    # Return the deserialized JSON payload.
    return json.load(handle)


def SaveNumPyArray(filePath: Union[str, Path], array: Any) -> str:
  """
  Persist one numerical array artifact as a ``.npy`` file.

  Parameters:
    filePath (str or pathlib.Path): Destination file path (extension ``.npy``).
    array (numpy.ndarray): Array to persist.

  Returns:
    str: The written artifact path as a string.
  """
  # Import NumPy lazily so the module import stays light.
  import numpy as np

  # Resolve the destination file path for cross-platform robustness.
  resolvedPath = Path(filePath)
  # Ensure the parent directory of the destination exists.
  resolvedPath.parent.mkdir(parents=True, exist_ok=True)
  # Persist the array in the standard NumPy binary format.
  np.save(resolvedPath, np.asarray(array))
  # Return the written artifact path as a plain string.
  return str(resolvedPath)


def SavePickleFile(filePath: Union[str, Path], state: Any) -> str:
  """
  Persist one reusable state object as a pickle ``.p`` file.

  The state can bundle arbitrary Python variables (labels, predictions,
  probability matrices, confusion matrices, training histories, metric
  dictionaries), so figures and analyses can be redrawn later from the
  pickle without re-running training.

  Parameters:
    filePath (str or pathlib.Path): Destination file path (extension ``.p``).
    state (object): Pickle-serializable state payload.

  Returns:
    str: The written artifact path as a string.
  """
  # Resolve the destination file path for cross-platform robustness.
  resolvedPath = Path(filePath)
  # Ensure the parent directory of the destination exists.
  resolvedPath.parent.mkdir(parents=True, exist_ok=True)
  # Serialize the state with the highest available pickle protocol.
  with resolvedPath.open("wb") as handle:
    # Dump the payload with the binary pickle protocol.
    pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
  # Return the written artifact path as a plain string.
  return str(resolvedPath)


def LoadPickleFile(filePath: Union[str, Path]) -> Any:
  """
  Restore one state object from a pickle ``.p`` file.

  Parameters:
    filePath (str or pathlib.Path): Source file path (extension ``.p``).

  Returns:
    object: The deserialized state payload.
  """
  # Resolve the source file path for cross-platform robustness.
  resolvedPath = Path(filePath)
  # Deserialize the pickle payload from disk.
  with resolvedPath.open("rb") as handle:
    # Load and return the state object.
    return pickle.load(handle)


# ==============================================================================
# NON-HMB STATISTICAL CALCULATION HELPERS.
# ==============================================================================


def SafeStandardDeviation(values):
  """
  Compute the sample standard deviation with an n=1 guard.

  Parameters:
    values (list or numpy.ndarray): Numeric sample values.

  Returns:
    float: Sample standard deviation, or 0.0 when fewer than two values.
  """
  # Convert the input to a one-dimensional NumPy array.
  array = np.asarray(list(values), dtype=np.float64)
  # Guard the ddof=1 computation for samples of size zero or one.
  return float(np.std(array, ddof=1)) if (len(array) > 1) else 0.0


def ComputePerClassMetrics(confMatrix, classNames=None, eps=1e-10):
  """
  Derive per-class precision, recall, and F1 from a confusion matrix.

  Parameters:
    confMatrix (numpy.ndarray): Square confusion matrix.
    classNames (list or None): Display names aligned with class indices.
    eps (float): Numerical stability constant.

  Returns:
    list[dict]: One metric dictionary per class with CamelCase keys.
  """
  # Convert the input to a floating-point NumPy array.
  matrix = np.asarray(confMatrix, dtype=np.float64)
  # Resolve the class count from the matrix shape.
  numClasses = matrix.shape[0]
  # Resolve the display names with indexed fallbacks.
  names = classNames or ["Class {}".format(i) for i in range(numClasses)]
  # Allocate the per-class result list.
  results = []
  # Iterate over every class index.
  for classIndex in range(numClasses):
    # Compute the predicted-positive count of the current class.
    predictedSum = matrix[:, classIndex].sum()
    # Compute the true-support count of the current class.
    trueSum = matrix[classIndex, :].sum()
    # Compute the per-class precision with an epsilon guard.
    precision = float(matrix[classIndex, classIndex] / (predictedSum + eps))
    # Compute the per-class recall with an epsilon guard.
    recall = float(matrix[classIndex, classIndex] / (trueSum + eps))
    # Compute the per-class F1 with an epsilon guard.
    f1 = float((2.0 * precision * recall) / (precision + recall + eps))
    # Append the per-class metric dictionary.
    results.append({
      "Class"    : names[classIndex],
      "Precision": precision,
      "Recall"   : recall,
      "F1"       : f1,
      "Support"  : int(trueSum),
    })
  # Return the per-class metric list.
  return results


def ComputeExpectedCalibrationError(probabilities, yTrue, numBins=15):
  """
  Compute the expected calibration error (ECE) of a classifier.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    yTrue (array-like): Integer true labels.
    numBins (int): Number of confidence bins.

  Returns:
    float: Expected calibration error in [0, 1].
  """
  # Convert the probability matrix to a NumPy array.
  matrix = np.asarray(probabilities, dtype=np.float64)
  # Convert the labels to a NumPy integer array.
  true = np.asarray(yTrue, dtype=np.int64)
  # Guard against empty inputs.
  if (len(true) == 0):
    # Return zero calibration error for an empty sample.
    return 0.0
  # Compute the predicted class of every sample.
  predictions = matrix.argmax(axis=1)
  # Compute the maximum (confidence) probability of every sample.
  confidences = matrix.max(axis=1)
  # Compute the correctness indicator of every sample.
  correct = (predictions == true).astype(np.float64)
  # Allocate the weighted error accumulator.
  totalError = 0.0
  # Iterate over the bin edges from zero to one.
  binEdges = np.linspace(0.0, 1.0, numBins + 1)
  # Iterate over every confidence bin.
  for binIndex in range(numBins):
    # Resolve the current bin's inclusive lower edge.
    lowerEdge = binEdges[binIndex]
    # Resolve the current bin's exclusive upper edge.
    upperEdge = binEdges[binIndex + 1]
    # Select the samples whose confidence falls inside this bin.
    inBin = (confidences >= lowerEdge) & (
      (confidences < upperEdge) if (binIndex < numBins - 1) else (confidences <= upperEdge))
    # Compute the number of samples inside the bin.
    binCount = int(inBin.sum())
    # Skip empty bins.
    if (binCount == 0):
      # Continue with the next bin.
      continue
    # Compute the mean confidence inside the bin.
    meanConfidence = float(confidences[inBin].mean())
    # Compute the mean correctness inside the bin.
    meanCorrectness = float(correct[inBin].mean())
    # Accumulate the bin's weighted |confidence minus accuracy| gap.
    totalError += (binCount / len(true)) * abs(meanConfidence - meanCorrectness)
  # Return the accumulated expected calibration error.
  return totalError


def BootstrapConfidenceInterval(values, confidenceLevel=0.95, numSamples=10000, seed=123):
  """
  Compute a bootstrap confidence interval for a mean metric.

  The function gracefully handles n=0 and n=1 by returning zeroed or
  single-value dictionaries without raising errors.

  Parameters:
    values (list or numpy.ndarray): Sample metric values.
    confidenceLevel (float): Interval coverage probability.
    numSamples (int): Number of bootstrap resamples.
    seed (int): Random seed for resampling reproducibility.

  Returns:
    dict: {"Mean", "Lower", "Upper", "Samples"} dictionary.
  """
  # Convert the input to a floating-point NumPy array.
  array = np.asarray(list(values), dtype=np.float64)
  # Handle the empty-sample case.
  if (len(array) == 0):
    # Return a fully zeroed result dictionary.
    return {"Mean": 0.0, "Lower": 0.0, "Upper": 0.0, "Samples": 0}
  # Handle the single-sample case.
  if (len(array) == 1):
    # Return the single value as every statistic.
    return {"Mean": float(array[0]), "Lower": float(array[0]), "Upper": float(array[0]), "Samples": 1}
  # Create a dedicated bootstrap random generator.
  generator = np.random.RandomState(seed)
  # Allocate the bootstrap mean collector.
  bootMeans = np.empty(numSamples, dtype=np.float64)
  # Draw every bootstrap resample.
  for sampleIndex in range(numSamples):
    # Draw a resample of the same size with replacement.
    resample = generator.choice(array, size=len(array), replace=True)
    # Store the resample mean.
    bootMeans[sampleIndex] = resample.mean()
  # Resolve the two-sided percentile tail mass.
  tailMass = (1.0 - confidenceLevel) / 2.0
  # Compute the lower percentile bound.
  lower = float(np.percentile(bootMeans, 100.0 * tailMass))
  # Compute the upper percentile bound.
  upper = float(np.percentile(bootMeans, 100.0 * (1.0 - tailMass)))
  # Return the bootstrap interval dictionary.
  return {"Mean": float(array.mean()), "Lower": lower, "Upper": upper, "Samples": int(len(array))}


def CohensDPaired(valuesA, valuesB):
  """
  Compute the paired-samples Cohen's d effect size.

  Parameters:
    valuesA (list or numpy.ndarray): First sample's metric values.
    valuesB (list or numpy.ndarray): Second sample's metric values.

  Returns:
    float: Paired Cohen's d (0.0 for degenerate samples).
  """
  # Convert both inputs to floating-point NumPy arrays.
  arrayA = np.asarray(list(valuesA), dtype=np.float64)
  # Convert the second input to a floating-point NumPy array.
  arrayB = np.asarray(list(valuesB), dtype=np.float64)
  # Guard against mismatched or degenerate samples.
  if ((len(arrayA) != len(arrayB)) or (len(arrayA) < 2)):
    # Return zero effect size for degenerate inputs.
    return 0.0
  # Compute the paired differences.
  differences = arrayA - arrayB
  # Compute the mean difference.
  meanDifference = float(differences.mean())
  # Compute the guarded standard deviation of the differences.
  sdDifference = SafeStandardDeviation(differences)
  # Guard against a zero difference standard deviation.
  if (sdDifference < 1e-12):
    # Return zero effect size for constant differences.
    return 0.0
  # Return the paired Cohen's d.
  return meanDifference / sdDifference


def McNemarTest(correctA, correctB):
  """
  Run McNemar's test on two paired per-sample correctness vectors.

  The test compares the discordant pairs (A right and B wrong versus A
  wrong and B right). The exact binomial form is used when the total
  discordant count is below 25, otherwise the chi-square statistic with
  continuity correction is used.

  Parameters:
    correctA (array-like): Binary correctness vector of classifier A.
    correctB (array-like): Binary correctness vector of classifier B.

  Returns:
    dict: {"Statistic", "PValue", "RightOnly", "WrongOnly", "Method"}
    dictionary, or degenerate NaN statistics for unusable inputs.
  """
  # Convert both correctness vectors to NumPy integer arrays.
  vectorA = np.asarray(list(correctA), dtype=np.int64)
  # Convert the second correctness vector to a NumPy integer array.
  vectorB = np.asarray(list(correctB), dtype=np.int64)
  # Guard against mismatched or empty inputs.
  if ((len(vectorA) != len(vectorB)) or (len(vectorA) < 1)):
    # Return a degenerate result when the test is undefined.
    return {"Statistic": float("nan"), "PValue": float("nan"), "RightOnly": 0, "WrongOnly": 0, "Method": "undefined"}
  # Count the samples where only classifier A is correct.
  rightOnly = int(np.sum((vectorA == 1) & (vectorB == 0)))
  # Count the samples where only classifier B is correct.
  wrongOnly = int(np.sum((vectorA == 0) & (vectorB == 1)))
  # Resolve the total discordant count.
  discordant = rightOnly + wrongOnly
  # Return a degenerate result when no discordant pair exists.
  if (discordant == 0):
    # Report a perfect agreement with a unit p-value.
    return {"Statistic": 0.0, "PValue": 1.0, "RightOnly": 0, "WrongOnly": 0, "Method": "no discordant pairs"}
  # Use the exact binomial form for small discordant counts.
  if (discordant < 25):
    # Resolve the two-sided exact binomial p-value.
    pValue = float(scipyStats.binomtest(min(rightOnly, wrongOnly), discordant, 0.5).pvalue)
    # Return the exact test result.
    return {"Statistic": float(min(rightOnly, wrongOnly)), "PValue": pValue, "RightOnly": rightOnly,
            "WrongOnly": wrongOnly,
            "Method"   : "exact binomial"}
  # Compute the continuity-corrected chi-square statistic.
  statistic = ((abs(rightOnly - wrongOnly) - 1.0) ** 2) / float(discordant)
  # Resolve the chi-square p-value with one degree of freedom.
  pValue = float(scipyStats.chi2.sf(statistic, df=1))
  # Return the chi-square test result.
  return {"Statistic": float(statistic), "PValue": pValue, "RightOnly": rightOnly, "WrongOnly": wrongOnly,
          "Method"   : "chi-square corrected"}


def BootstrapPairedDifference(valuesA, valuesB, confidenceLevel=0.95, numSamples=10000, seed=123):
  """
  Bootstrap the confidence interval of a paired difference of means.

  Parameters:
    valuesA (array-like): First sample's metric values.
    valuesB (array-like): Second sample's metric values.
    confidenceLevel (float): Interval coverage probability.
    numSamples (int): Bootstrap resample count.
    seed (int): Bootstrap random seed.

  Returns:
    dict: {"MeanDifference", "Lower", "Upper", "Samples"} dictionary.
  """
  # Convert the first input to a floating-point NumPy array.
  arrayA = np.asarray(list(valuesA), dtype=np.float64)
  # Convert the second input to a floating-point NumPy array.
  arrayB = np.asarray(list(valuesB), dtype=np.float64)
  # Guard against mismatched or degenerate inputs.
  if ((len(arrayA) != len(arrayB)) or (len(arrayA) == 0)):
    # Return a zeroed degenerate interval.
    return {"MeanDifference": 0.0, "Lower": 0.0, "Upper": 0.0, "Samples": 0}
  # Create a dedicated bootstrap random generator.
  generator = np.random.RandomState(seed)
  # Resolve the paired difference mean.
  meanDifference = float(np.mean(arrayA - arrayB))
  # Handle the single-sample case without resampling.
  if (len(arrayA) == 1):
    # Return the degenerate single-pair interval.
    return {"MeanDifference": meanDifference, "Lower": meanDifference, "Upper": meanDifference, "Samples": 1}
  # Allocate the bootstrap difference collector.
  bootDifferences = np.empty(numSamples, dtype=np.float64)
  # Iterate over every bootstrap resample.
  for sampleIndex in range(numSamples):
    # Draw the paired resample indices with replacement.
    indices = generator.randint(0, len(arrayA), size=len(arrayA))
    # Store the resampled paired mean difference.
    bootDifferences[sampleIndex] = np.mean(arrayA[indices] - arrayB[indices])
  # Resolve the two-sided percentile tail mass.
  tailMass = (1.0 - confidenceLevel) / 2.0
  # Compute the lower percentile bound.
  lower = float(np.percentile(bootDifferences, 100.0 * tailMass))
  # Compute the upper percentile bound.
  upper = float(np.percentile(bootDifferences, 100.0 * (1.0 - tailMass)))
  # Return the paired difference interval dictionary.
  return {"MeanDifference": meanDifference, "Lower": lower, "Upper": upper, "Samples": int(len(arrayA))}


def ComputeBrierScore(probabilities, yTrue):
  """
  Compute the multi-class Brier score of a probability matrix.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    yTrue (array-like): Integer true labels.

  Returns:
    float: Brier score in [0, 2] (lower is better).
  """
  # Convert the probability matrix to a NumPy array.
  matrix = np.asarray(probabilities, dtype=np.float64)
  # Convert the labels to a NumPy integer array.
  true = np.asarray(yTrue, dtype=np.int64)
  # Guard against empty inputs.
  if (len(true) == 0):
    # Return zero score for an empty sample.
    return 0.0
  # Build the one-hot encoded true probability matrix.
  oneHot = np.zeros_like(matrix)
  # Set the true-class probability entries.
  oneHot[np.arange(len(true)), true] = 1.0
  # Return the mean squared probability deviation.
  return float(np.mean(np.sum((matrix - oneHot) ** 2, axis=1)))


# ==============================================================================
# STATISTICAL VALIDATION OF CLASSIFIER COMPARISONS.
# ==============================================================================


def BuildPerClassReport(yTrue, yPred, numClasses, classNames=None):
  """
  Build the per-class metric table from the predictions.

  Parameters:
    yTrue (array-like): Integer true labels.
    yPred (array-like): Integer predicted labels.
    numClasses (int): Number of classes.
    classNames (list or None): Display names aligned with class indices.

  Returns:
    list[dict]: Per-class precision, recall, F1, and support records.
  """
  # Compute the confusion matrix of the predictions exactly as the pipeline does.
  confusion = confusion_matrix(np.asarray(yTrue, dtype=np.int64), np.asarray(yPred, dtype=np.int64),
                               labels=list(range(numClasses)))
  # Derive the per-class metric records from the matrix.
  return ComputePerClassMetrics(confusion, classNames=classNames)


def BuildCalibrationReport(probabilities, yTrue, numBins=15):
  """
  Summarize classifier calibration with the expected calibration error.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    yTrue (array-like): Integer true labels.
    numBins (int): Number of calibration bins.

  Returns:
    dict: {"ExpectedCalibrationError"} summary.
  """
  # Compute the expected calibration error of the predictions.
  error = ComputeExpectedCalibrationError(probabilities, yTrue, numBins=numBins)
  # Return the calibration summary dictionary.
  return {"ExpectedCalibrationError": error}


def ExportStatisticalReport(statistics, outputDirectory, fileName="StatisticalReport.json"):
  """
  Persist the statistical validation report inside an experiment folder.

  Parameters:
    statistics (dict): Serializable statistical report dictionary.
    outputDirectory (str): Target directory (normally Aggregated/).
    fileName (str): Artifact file name.

  Returns:
    str: The written report path.
  """
  # Ensure the output directory exists.
  os.makedirs(outputDirectory, exist_ok=True)
  # Compose the report artifact path.
  reportPath = os.path.join(outputDirectory, fileName)
  # Dump the statistics dictionary as an indented JSON file.
  DumpJsonFile(reportPath, statistics)
  # Return the written report path.
  return reportPath


def CompareClassifiers(nameA, correctA, nameB, correctB, yTrue=None, probabilitiesA=None, probabilitiesB=None,
                       confidenceLevel=0.95, numSamples=10000, seed=123):
  """
  Compare two classifiers over paired per-sample correctness vectors.

  The comparison runs McNemar's test over the discordant correctness pairs,
  a paired bootstrap confidence interval of the accuracy difference, and
  Cohen's d over the paired correctness indicators, so every model-zoo and
  fusion comparison carries the same uncertainty quantification as the
  primary multi-seed protocol.

  Parameters:
    nameA (str): First classifier's display name.
    correctA (array-like): Binary per-sample correctness of classifier A.
    nameB (str): Second classifier's display name.
    correctB (array-like): Binary per-sample correctness of classifier B.
    yTrue (array-like or None): Shared true labels for the optional metric
      bootstrap.
    probabilitiesA (numpy.ndarray or None): (N, K) probabilities of A.
    probabilitiesB (numpy.ndarray or None): (N, K) probabilities of B.
    confidenceLevel (float): Interval coverage probability.
    numSamples (int): Bootstrap resample count.
    seed (int): Bootstrap random seed.

  Returns:
    dict: CamelCase comparison record with tests and effect size.
  """
  # Run McNemar's test over the paired correctness vectors.
  mcNemar = McNemarTest(correctA, correctB)
  # Bootstrap the paired accuracy difference interval.
  accuracyDifference = BootstrapPairedDifference(correctA, correctB, confidenceLevel=confidenceLevel,
                                                 numSamples=numSamples, seed=seed)
  # Compute the paired Cohen's d over the correctness indicators.
  effectSize = CohensDPaired(correctA, correctB)
  # Assemble the comparison record with CamelCase keys.
  record = {
    "NameA"             : nameA,
    "NameB"             : nameB,
    "McNemarTest"       : mcNemar,
    "AccuracyDifference": accuracyDifference,
    "CohensD"           : effectSize,
    "AccuracyA"         : float(np.mean(np.asarray(list(correctA), dtype=np.float64))) if (
      len(list(correctA)) > 0) else 0.0,
    "AccuracyB"         : float(np.mean(np.asarray(list(correctB), dtype=np.float64))) if (
      len(list(correctB)) > 0) else 0.0,
  }
  # Run the optional Macro-F1 paired bootstrap when the full artifacts exist.
  if ((yTrue is not None) and (probabilitiesA is not None) and (probabilitiesB is not None)):
    # Resolve the paired prediction vectors.
    predictionsA = np.asarray(probabilitiesA).argmax(axis=1)
    # Resolve B's paired prediction vector.
    predictionsB = np.asarray(probabilitiesB).argmax(axis=1)
    # Convert the labels to an integer array.
    labels = np.asarray(yTrue, dtype=np.int64)
    # Resolve the shared sample count.
    sampleCount = len(labels)
    # Compute the two classifiers' Macro-F1 point estimates.
    macroF1A = float(f1_score(labels, predictionsA, average="macro", zero_division=0))
    # Compute B's Macro-F1 point estimate.
    macroF1B = float(f1_score(labels, predictionsB, average="macro", zero_division=0))
    # Create the dedicated bootstrap generator.
    generator = np.random.RandomState(seed)
    # Allocate the bootstrap F1 difference collector.
    bootDifferences = np.empty(numSamples, dtype=np.float64)
    # Draw every bootstrap resample of the paired F1 difference.
    for sampleIndex in range(numSamples):
      # Draw the resample indices with replacement.
      indices = generator.randint(0, sampleCount, size=sampleCount)
      # Compute the resampled Macro-F1 difference.
      bootDifferences[sampleIndex] = (
        f1_score(labels[indices], predictionsA[indices], average="macro", zero_division=0) -
        f1_score(labels[indices], predictionsB[indices], average="macro", zero_division=0))
    # Resolve the two-sided percentile tail mass.
    tailMass = (1.0 - confidenceLevel) / 2.0
    # Store the Macro-F1 paired comparison into the record.
    record["MacroF1Difference"] = {
      "MacroF1A"  : macroF1A,
      "MacroF1B"  : macroF1B,
      "Difference": macroF1A - macroF1B,
      "Lower"     : float(np.percentile(bootDifferences, 100.0 * tailMass)),
      "Upper"     : float(np.percentile(bootDifferences, 100.0 * (1.0 - tailMass))),
    }
  # Return the assembled comparison record.
  return record


def BuildPairwiseComparisons(names, correctnessVectors, yTrue=None, probabilityMatrices=None, confidenceLevel=0.95,
                             numSamples=10000, seed=123):
  """
  Build every unordered pairwise classifier comparison record.

  Parameters:
    names (list[str]): Classifier display names in vector order.
    correctnessVectors (list[array-like]): Per-classifier binary per-sample
      correctness vectors.
    yTrue (array-like or None): Shared true labels for the metric bootstrap.
    probabilityMatrices (list or None): Per-classifier (N, K) probability
      matrices aligned with names.
    confidenceLevel (float): Interval coverage probability.
    numSamples (int): Bootstrap resample count.
    seed (int): Bootstrap random seed.

  Returns:
    list[dict]: One comparison record per unordered classifier pair.
  """
  # Allocate the pairwise comparison record list.
  comparisons = []
  # Iterate over every unordered classifier pair.
  for indexA in range(len(names)):
    # Iterate over the later classifiers only.
    for indexB in range(indexA + 1, len(names)):
      # Resolve A's optional probability matrix aligned with the A index.
      probabilityA = probabilityMatrices[indexA] if (probabilityMatrices is not None) else None
      # Resolve B's optional probability matrix aligned with the B index.
      probabilityB = probabilityMatrices[indexB] if (probabilityMatrices is not None) else None
      # Build the pairwise comparison record.
      comparisons.append(CompareClassifiers(
        names[indexA], correctnessVectors[indexA],
        names[indexB], correctnessVectors[indexB],
        yTrue=yTrue, probabilitiesA=probabilityA, probabilitiesB=probabilityB,
        confidenceLevel=confidenceLevel, numSamples=numSamples, seed=seed))
  # Return the pairwise comparison records.
  return comparisons


def FormatClassifierComparison(comparison):
  """
  Format one classifier comparison record as summary lines.

  Parameters:
    comparison (dict): Record produced by CompareClassifiers.

  Returns:
    list[str]: Human-readable summary lines for logging.
  """
  # Allocate the summary line list.
  lines = []
  # Compose the headline accuracy comparison line.
  lines.append("{} vs {}: accuracy {:.4f} vs {:.4f} (difference {:+.4f}, 95% CI {:+.4f} to {:+.4f}).".format(
    comparison["NameA"], comparison["NameB"], comparison["AccuracyA"], comparison["AccuracyB"],
    comparison["AccuracyDifference"]["MeanDifference"], comparison["AccuracyDifference"]["Lower"],
    comparison["AccuracyDifference"]["Upper"]))
  # Compose the McNemar summary line.
  mcNemar = comparison["McNemarTest"]
  # Report the test only when it is defined.
  if (mcNemar.get("Method", "undefined") != "undefined"):
    # Append the McNemar summary line.
    lines.append("  McNemar ({}): statistic = {:.4f}, p = {:.4f} (discordant {} vs {}).".format(
      mcNemar["Method"], mcNemar["Statistic"], mcNemar["PValue"], mcNemar["RightOnly"], mcNemar["WrongOnly"]))
  # Compose the optional Macro-F1 comparison line.
  if ("MacroF1Difference" in comparison):
    # Unpack the Macro-F1 comparison record.
    macroRecord = comparison["MacroF1Difference"]
    # Append the Macro-F1 summary line.
    lines.append("  Macro-F1: {:.4f} vs {:.4f} (difference {:+.4f}, 95% CI {:+.4f} to {:+.4f}).".format(
      macroRecord["MacroF1A"], macroRecord["MacroF1B"], macroRecord["Difference"], macroRecord["Lower"],
      macroRecord["Upper"]))
  # Return the formatted summary lines.
  return lines


# ==============================================================================
# SHARED STUDY FOLDERS, LOGGING, AND RUN METADATA HELPERS.
# ==============================================================================


def MakeStudyFolder(studyName, resultsRoot="Results"):
  """
  Create the single timestamped study folder for a multi-model study.

  The folder follows ``Results/{StudyName}_{Timestamp}/`` and pre-creates the
  shared ``Aggregated/`` subfolder. Every member model (or every fusion
  mechanism) owns its complete experiment folder directly inside the study
  folder, so no split subfolders are forced at the study level.

  Parameters:
    studyName (str): Canonical study name used in the folder name.
    resultsRoot (str): Root directory for all study outputs.

  Returns:
    str: Absolute path of the created study folder.
  """
  # Build the timestamp token with second resolution.
  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  # Compose the study folder name from the study name and timestamp.
  studyFolder = os.path.join(resultsRoot, "{}_{}".format(studyName, timestamp))
  # Create the study root folder with intermediate directories.
  os.makedirs(studyFolder, exist_ok=True)
  # Create the shared Aggregated subfolder inside the study root.
  os.makedirs(os.path.join(studyFolder, "Aggregated"), exist_ok=True)
  # Return the study folder path to the caller.
  return studyFolder


def SetupLogging(studyFolder, consoleLevel=logging.INFO, fileLevel=logging.DEBUG):
  """
  Configure logging that mirrors to the console and a persistent log file.

  Parameters:
    studyFolder (str): Study folder receiving ``execution.log``.
    consoleLevel (int): Console handler threshold.
    fileLevel (int): File handler threshold.

  Returns:
    logging.Logger: Configured application logger.
  """
  # Resolve the persistent log file path inside the study folder.
  logFilePath = os.path.join(studyFolder, "execution.log")
  # Build a named logger for the project.
  logger = logging.getLogger("ViTProject")
  # Reset any handlers attached by previous invocations.
  logger.handlers.clear()
  # Allow all records through the logger itself; handlers filter individually.
  logger.setLevel(min(consoleLevel, fileLevel))
  # Build the console handler at the requested console level.
  consoleHandler = logging.StreamHandler(sys.stdout)
  # Assign the console threshold level.
  consoleHandler.setLevel(consoleLevel)
  # Build the file handler at the requested file level.
  fileHandler = logging.FileHandler(logFilePath, encoding="utf-8")
  # Assign the file threshold level.
  fileHandler.setLevel(fileLevel)
  # Share one compact formatter between both handlers.
  formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
  # Attach the formatter to the console handler.
  consoleHandler.setFormatter(formatter)
  # Attach the formatter to the file handler.
  fileHandler.setFormatter(formatter)
  # Register the console handler on the logger.
  logger.addHandler(consoleHandler)
  # Register the file handler on the logger.
  logger.addHandler(fileHandler)
  # Prevent duplicated emission through ancestor loggers.
  logger.propagate = False
  # Return the configured logger.
  return logger


def WriteRunMetadata(studyFolder, metadata):
  """
  Persist run metadata JSON inside a study folder.

  Parameters:
    studyFolder (str): Study folder receiving ``metadata.json``.
    metadata (dict): Serializable run metadata dictionary.

  Returns:
    None
  """
  # Merge environment information into the metadata snapshot.
  enrichedMetadata = dict(metadata)
  # Record the PyTorch version for environment provenance.
  enrichedMetadata["TorchVersion"] = torch.__version__
  # Record the CUDA availability flag.
  enrichedMetadata["CudaAvailable"] = torch.cuda.is_available()
  # Record the GPU name when CUDA is available.
  enrichedMetadata["GpuName"] = torch.cuda.get_device_name(0) if (torch.cuda.is_available()) else None
  # Dump the enriched metadata to the study folder.
  DumpJsonFile(os.path.join(studyFolder, "metadata.json"), enrichedMetadata)


# ==============================================================================
# PROBABILITY-LEVEL FIGURE HELPERS (HMB DOES NOT PROVIDE).
# ==============================================================================


def _EnsureDirectory(outputDirectory):
  """
  Ensure the output directory exists before writing an artifact.

  Parameters:
    outputDirectory (str): Target directory for plot artifacts.

  Returns:
    str: The validated output directory.
  """
  # Create the output directory when it does not exist.
  os.makedirs(outputDirectory, exist_ok=True)
  # Return the validated directory path.
  return outputDirectory


def _SaveFigure(figure, outputDirectory, fileName, dpi=300):
  """
  Save and close one figure with the configured DPI.

  Parameters:
    figure (matplotlib.figure.Figure): Figure to persist.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name without timestamp.
    dpi (int): Output resolution in dots per inch.

  Returns:
    str: The written artifact path.
  """
  # Resolve the artifact path inside the output directory.
  artifactPath = os.path.join(_EnsureDirectory(outputDirectory), fileName)
  # Write the figure to disk at the requested DPI.
  figure.savefig(artifactPath, dpi=dpi, bbox_inches="tight")
  # Close the figure to release its memory.
  plt.close(figure)
  # Return the written artifact path.
  return artifactPath


def PlotReliabilityDiagram(probabilities, yTrue, outputDirectory, fileName="ReliabilityDiagram.png", numBins=15,
                           dpi=300):
  """
  Plot the calibration reliability diagram with the identity diagonal.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    yTrue (array-like): Integer true labels.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    numBins (int): Number of confidence bins.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Convert the probability matrix to a NumPy array.
  matrix = np.asarray(probabilities, dtype=np.float64)
  # Convert the labels to a NumPy integer array.
  true = np.asarray(yTrue, dtype=np.int64)
  # Compute the confidence of every sample.
  confidences = matrix.max(axis=1)
  # Compute the correctness indicator of every sample.
  correct = (matrix.argmax(axis=1) == true).astype(np.float64)
  # Resolve the confidence bin edges.
  binEdges = np.linspace(0.0, 1.0, numBins + 1)
  # Resolve the bin centers for plotting.
  binCenters = 0.5 * (binEdges[:-1] + binEdges[1:])
  # Allocate the per-bin accuracy and weight arrays.
  binAccuracies = np.zeros(numBins)
  binWeights = np.zeros(numBins)
  # Iterate over every confidence bin.
  for binIndex in range(numBins):
    # Resolve the current bin's edges.
    lowerEdge = binEdges[binIndex]
    upperEdge = binEdges[binIndex + 1]
    # Select the samples inside this bin.
    inBin = (confidences >= lowerEdge) & (
      (confidences < upperEdge) if (binIndex < numBins - 1) else (confidences <= upperEdge))
    # Record the bin's sample weight.
    binWeights[binIndex] = inBin.mean()
    # Record the bin's mean accuracy when non-empty.
    if (inBin.sum() > 0):
      # Store the mean correctness of the bin.
      binAccuracies[binIndex] = correct[inBin].mean()
  # Create the reliability figure.
  figure, axis = plt.subplots(figsize=(6, 6))
  # Draw the perfectly calibrated diagonal.
  axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
  # Draw the observed reliability bars.
  axis.bar(binCenters, binAccuracies, width=(1.0 / numBins), edgecolor="black", alpha=0.75, label="Model")
  # Configure the axes, legend, and title.
  axis.set_xlabel("Predicted confidence")
  axis.set_ylabel("Observed accuracy")
  axis.set_xlim(0, 1)
  axis.set_ylim(0, 1)
  axis.legend(fontsize=9)
  axis.set_title("Reliability diagram")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotPerClassMetrics(perClassRecords, outputDirectory, fileName="PerClassMetrics.png", dpi=300):
  """
  Plot grouped per-class precision, recall, and F1 bars.

  Parameters:
    perClassRecords (list[dict]): Records with Class, Precision, Recall, and F1.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Extract the class display names.
  classNames = [record["Class"] for record in perClassRecords]
  # Extract the precision values.
  precisions = [record["Precision"] for record in perClassRecords]
  # Extract the recall values.
  recalls = [record["Recall"] for record in perClassRecords]
  # Extract the F1 values.
  f1s = [record["F1"] for record in perClassRecords]
  # Resolve the grouped bar positions.
  positions = np.arange(len(classNames))
  # Resolve the bar width for three groups.
  barWidth = 0.25
  # Create the grouped bar figure.
  figure, axis = plt.subplots(figsize=(9, 5))
  # Draw the precision bars.
  axis.bar(positions - barWidth, precisions, barWidth, label="Precision")
  # Draw the recall bars.
  axis.bar(positions, recalls, barWidth, label="Recall")
  # Draw the F1 bars.
  axis.bar(positions + barWidth, f1s, barWidth, label="F1")
  # Configure the ticks, legend, grid, and title.
  axis.set_xticks(positions)
  axis.set_xticklabels(classNames)
  axis.set_ylim(0, 1.05)
  axis.legend(fontsize=9)
  axis.grid(axis="y", alpha=0.25)
  axis.set_ylabel("Score")
  axis.set_title("Per-class precision, recall, and F1")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotPrecisionRecallCurves(probabilities, yTrue, classNames, outputDirectory, fileName="PrecisionRecallCurves.png",
                              dpi=300):
  """
  Plot one-vs-rest precision-recall curves for every class.

  Each class's legend entry reports its average precision (AP), the standard
  summary of the area under the precision-recall curve, complementing the
  ROC view on the underrepresented classes.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    yTrue (array-like): Integer true labels.
    classNames (list): Display names aligned with class indices.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Import the metric machinery lazily.
  from sklearn.metrics import average_precision_score, precision_recall_curve
  from sklearn.preprocessing import label_binarize

  # Convert the labels to a NumPy integer array.
  true = np.asarray(yTrue, dtype=np.int64)
  # Resolve the class count from the probability matrix.
  classCount = np.asarray(probabilities).shape[1]
  # Binarize the labels into one-vs-rest indicator columns.
  binarized = label_binarize(true, classes=list(range(classCount)))
  # Create the precision-recall figure.
  figure, axis = plt.subplots(figsize=(6.5, 6))
  # Iterate over every class index.
  for classIndex in range(classCount):
    # Guard against classes absent from the labels.
    if (binarized[:, classIndex].sum() == 0):
      # Skip plotting this absent class.
      continue
    # Compute the precision and recall operating points of this class.
    precisions, recalls, _ = precision_recall_curve(binarized[:, classIndex], np.asarray(probabilities)[:, classIndex])
    # Compute the average precision of this class.
    averagePrecision = average_precision_score(binarized[:, classIndex], np.asarray(probabilities)[:, classIndex])
    # Draw this class's precision-recall curve.
    axis.plot(recalls, precisions, linewidth=1.5,
              label="{} (AP = {:.3f})".format(classNames[classIndex], averagePrecision))
  # Configure the axes, legend, and title.
  axis.set_xlabel("Recall")
  axis.set_ylabel("Precision")
  axis.set_xlim(0, 1)
  axis.set_ylim(0, 1.05)
  axis.legend(fontsize=9, loc="lower left")
  axis.set_title("One-vs-rest precision-recall curves")
  axis.grid(alpha=0.25)
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotScoreDistributions(probabilities, yTrue, classNames, outputDirectory, fileName="ScoreDistributions.png",
                           dpi=300):
  """
  Plot per-class predicted-probability histograms split by correctness.

  The figure exposes class-wise confidence behavior: for every class the
  histogram of that class's predicted probability is drawn separately for
  correct and incorrect predictions, which is the standard failure-analysis
  view requested by manuscript rubrics.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    yTrue (array-like): Integer true labels.
    classNames (list): Display names aligned with class indices.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Convert the probability matrix to a NumPy array.
  matrix = np.asarray(probabilities, dtype=np.float64)
  # Convert the labels to a NumPy integer array.
  true = np.asarray(yTrue, dtype=np.int64)
  # Resolve the class count from the probability matrix.
  classCount = matrix.shape[1]
  # Create one panel per class in two rounded columns.
  columnCount = min(classCount, 2)
  # Resolve the panel row count.
  rowCount = int(np.ceil(classCount / columnCount))
  # Create the panel figure.
  figure, axes = plt.subplots(rowCount, columnCount, figsize=(6.5 * columnCount, 4.2 * rowCount))
  # Normalize the axes object into a flat array.
  flatAxes = np.asarray(axes).reshape(-1)
  # Compute the predicted class of every sample.
  predicted = matrix.argmax(axis=1)
  # Compute the correctness indicator of every sample.
  correct = (predicted == true)
  # Iterate over every class panel.
  for classIndex in range(classCount):
    # Resolve the panel axis.
    axis = flatAxes[classIndex]
    # Select this class's predicted probabilities for correct samples.
    correctScores = matrix[correct, classIndex] if (correct.any()) else np.zeros(0)
    # Select this class's predicted probabilities for incorrect samples.
    incorrectScores = matrix[(~correct), classIndex] if ((~correct).any()) else np.zeros(0)
    # Draw the correct-sample histogram.
    axis.hist(correctScores, bins=25, range=(0.0, 1.0), alpha=0.65, color="tab:green",
              label="Correct (n = {})".format(len(correctScores)))
    # Draw the incorrect-sample histogram.
    axis.hist(incorrectScores, bins=25, range=(0.0, 1.0), alpha=0.65, color="tab:red",
              label="Incorrect (n = {})".format(len(incorrectScores)))
    # Configure the panel.
    axis.set_title(classNames[classIndex], fontsize=11)
    axis.set_xlabel("Predicted probability of class")
    axis.set_ylabel("Number of samples")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
  # Disable any leftover trailing panels.
  for panelIndex in range(classCount, len(flatAxes)):
    # Hide the unused panel.
    flatAxes[panelIndex].axis("off")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotModelRanking(rankingRecords, outputDirectory, fileName="ModelZooRanking.png", dpi=300,
                     selectionMetric="TestMacroF1", topK=0):
  """
  Plot the model-zoo ranking as a horizontal bar chart of the selection metric.

  Parameters:
    rankingRecords (list[dict]): Records with Model and the selection metric
      key, sorted or unsorted; optional TestAccuracyBootstrap interval fields
      annotate the bars.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.
    selectionMetric (str): Metric key driving the ranking (for example
      "TestMacroF1" or "TestAccuracy").
    topK (int): Number of top models highlighted for the fusion study (0
      disables the highlight).

  Returns:
    str: The written artifact path.
  """
  # Sort the ranking records by the selection metric in descending order.
  sortedRecords = sorted(rankingRecords, key=lambda record: record[selectionMetric], reverse=True)
  # Resolve the model display names in ranked order.
  modelNames = [record["Model"] for record in sortedRecords]
  # Resolve the selection metric values in ranked order.
  metricValues = [float(record[selectionMetric]) for record in sortedRecords]
  # Resolve the bar colors highlighting the top-K selection.
  colors = ["tab:red" if ((topK > 0) and (index < topK)) else "tab:blue" for index in range(len(sortedRecords))]
  # Create the horizontal ranking figure.
  figure, axis = plt.subplots(figsize=(9, 0.6 * max(len(sortedRecords), 1) + 1.4))
  # Draw the horizontal ranking bars.
  axis.barh(range(len(sortedRecords)), metricValues, color=colors)
  # Invert the y axis so the best model lands on top.
  axis.invert_yaxis()
  # Annotate every bar with its metric value and optional interval.
  for (index, record) in enumerate(sortedRecords):
    # Compose the base annotation from the metric value.
    annotation = "{:.4f}".format(metricValues[index])
    # Resolve the optional bootstrap interval of the metric.
    interval = record.get("{}Bootstrap".format(selectionMetric)) or record.get("TestAccuracyBootstrap")
    # Extend the annotation when the interval exists.
    if (isinstance(interval, dict) and ("Lower" in interval) and ("Upper" in interval)):
      # Append the interval text to the annotation.
      annotation += " [{:.4f}, {:.4f}]".format(interval["Lower"], interval["Upper"])
    # Place the annotation to the right of the bar.
    axis.text(metricValues[index] + 0.006, index + 0.18, annotation, va="center", fontsize=9)
  # Configure the tick positions and model labels.
  axis.set_yticks(range(len(sortedRecords)))
  # Assign the model names to the y tick labels.
  axis.set_yticklabels(modelNames, fontsize=10)
  # Configure the axis labels and title.
  axis.set_xlabel(selectionMetric)
  axis.set_title("Model-zoo ranking by {} (red = top {} for fusion)".format(selectionMetric, topK) if (topK > 0)
                 else "Model-zoo ranking by {}".format(selectionMetric))
  # Guard the x range when every metric is perfect.
  axis.set_xlim(0, min(max(metricValues) + 0.12, 1.05) if (metricValues) else 1.0)
  # Add a light x grid.
  axis.grid(axis="x", alpha=0.25)
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotModelComparisonMatrix(comparisonRecords, outputDirectory, fileName="ModelComparisonMatrix.png", dpi=300):
  """
  Plot the grouped per-metric comparison of every model-zoo member.

  Parameters:
    comparisonRecords (list[dict]): Records with Model plus TestAccuracy,
      TestMacroF1, and TestRocAuc keys.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Resolve the model display names.
  modelNames = [record["Model"] for record in comparisonRecords]
  # Resolve the compared metric names.
  metricNames = ["TestAccuracy", "TestMacroF1", "TestRocAuc"]
  # Resolve the metric display labels.
  metricLabels = ["Accuracy", "Macro-F1", "ROC-AUC"]
  # Resolve the number of compared models.
  modelCount = len(modelNames)
  # Resolve the grouped bar positions.
  positions = np.arange(len(metricNames))
  # Resolve the bar width across the model groups.
  barWidth = 0.8 / max(modelCount, 1)
  # Create the grouped comparison figure.
  figure, axis = plt.subplots(figsize=(10, 5))
  # Iterate over every compared model.
  for (modelIndex, record) in enumerate(comparisonRecords):
    # Resolve this model's metric values.
    values = [float(record[metricName]) for metricName in metricNames]
    # Resolve the offset of this model's bar group.
    offset = (modelIndex - (modelCount - 1) / 2.0) * barWidth
    # Draw this model's grouped bars.
    axis.bar(positions + offset, values, barWidth * 0.92, label=record["Model"])
  # Configure the tick positions and metric labels.
  axis.set_xticks(positions)
  # Assign the metric display labels.
  axis.set_xticklabels(metricLabels)
  # Configure the axis limits, legend, grid, and title.
  axis.set_ylim(0, 1.12)
  # Place the legend below the plot to avoid overlaps.
  axis.legend(fontsize=9, ncol=min(modelCount, 3), loc="upper center", bbox_to_anchor=(0.5, -0.08))
  # Add a light y grid.
  axis.grid(axis="y", alpha=0.25)
  # Set the metric label.
  axis.set_ylabel("Score")
  # Set the comparison title.
  axis.set_title("Model-zoo test-set comparison")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotResourceProfile(resourceRecords, outputDirectory, fileName="ResourceProfileComparison.png", dpi=300):
  """
  Plot the wall-time and energy comparison across monitored runs.

  Parameters:
    resourceRecords (list[dict]): Records with Label, TotalSeconds,
      CpuEnergyJoules, and GpuEnergyJoules keys.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Resolve the run display labels.
  labels = [record["Label"] for record in resourceRecords]
  # Resolve the wall-time seconds per run.
  totalSeconds = [float(record.get("TotalSeconds", 0.0)) for record in resourceRecords]
  # Resolve the CPU energy joules per run.
  cpuEnergy = [float(record.get("CpuEnergyJoules", 0.0)) for record in resourceRecords]
  # Resolve the GPU energy joules per run.
  gpuEnergy = [float(record.get("GpuEnergyJoules", 0.0)) for record in resourceRecords]
  # Create the two-panel time-and-energy figure.
  figure, axes = plt.subplots(1, 2, figsize=(12, 0.55 * max(len(labels), 1) + 2.6))
  # Draw the horizontal wall-time bars.
  axes[0].barh(range(len(labels)), totalSeconds, color="tab:blue")
  # Invert the time axis so the first run lands on top.
  axes[0].invert_yaxis()
  # Annotate every wall-time bar.
  for (index, value) in enumerate(totalSeconds):
    # Annotate the bar with its seconds value.
    axes[0].text(value, index, " {:.1f}s".format(value), va="center", fontsize=9)
  # Configure the time panel.
  axes[0].set_yticks(range(len(labels)))
  # Assign the run labels.
  axes[0].set_yticklabels(labels, fontsize=9)
  # Set the time axis label.
  axes[0].set_xlabel("Wall time (s)")
  # Set the time panel title.
  axes[0].set_title("Execution time")
  # Add a light x grid.
  axes[0].grid(axis="x", alpha=0.25)
  # Resolve the stacked energy bar positions.
  positions = np.arange(len(labels))
  # Draw the stacked CPU energy bars.
  axes[1].barh(positions, cpuEnergy, color="tab:orange", label="CPU")
  # Draw the stacked GPU energy bars.
  axes[1].barh(positions, gpuEnergy, left=cpuEnergy, color="tab:green", label="GPU")
  # Invert the energy axis so the first run lands on top.
  axes[1].invert_yaxis()
  # Annotate every total energy bar.
  for (index, (cpuValue, gpuValue)) in enumerate(zip(cpuEnergy, gpuEnergy)):
    # Annotate the bar with the total joules.
    axes[1].text(cpuValue + gpuValue, index, " {:.0f} J".format(cpuValue + gpuValue), va="center", fontsize=9)
  # Configure the energy panel.
  axes[1].set_yticks(positions)
  # Assign the run labels.
  axes[1].set_yticklabels(labels, fontsize=9)
  # Set the energy axis label.
  axes[1].set_xlabel("Energy (J)")
  # Set the energy panel title.
  axes[1].set_title("Energy consumption")
  # Add the energy legend.
  axes[1].legend(fontsize=9, loc="lower right")
  # Add a light x grid.
  axes[1].grid(axis="x", alpha=0.25)
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotFusionComparison(comparisonRecords, outputDirectory, fileName="FusionComparison.png", dpi=300):
  """
  Plot the fused mechanisms against the individual members on the test split.

  Parameters:
    comparisonRecords (list[dict]): Records with Name, Kind ("Member" or
      "Fusion"), TestAccuracy, and TestMacroF1 keys.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Resolve the display names of every compared record.
  names = [record["Name"] for record in comparisonRecords]
  # Resolve the test accuracy values.
  accuracies = [float(record["TestAccuracy"]) for record in comparisonRecords]
  # Resolve the test Macro-F1 values.
  macroF1s = [float(record["TestMacroF1"]) for record in comparisonRecords]
  # Resolve the bar colors from the record kind.
  colors = ["tab:gray" if (record.get("Kind") == "Member") else "tab:red" for record in comparisonRecords]
  # Resolve the grouped bar positions.
  positions = np.arange(len(names))
  # Resolve the bar width for two groups.
  barWidth = 0.35
  # Create the grouped fusion comparison figure.
  figure, axis = plt.subplots(figsize=(max(9, 0.9 * len(names)), 5))
  # Draw the accuracy bars.
  axis.bar(positions - (barWidth / 2.0), accuracies, barWidth, label="Accuracy", color=colors, alpha=0.95)
  # Draw the Macro-F1 bars.
  axis.bar(positions + (barWidth / 2.0), macroF1s, barWidth, label="Macro-F1", color=colors, alpha=0.65,
           hatch="//")
  # Annotate every bar with its value (rotated to avoid adjacent-label overlap).
  for (position, value) in zip(positions - (barWidth / 2.0), accuracies):
    # Annotate the accuracy bar with a rotated label.
    axis.text(position, value + 0.012, "{:.3f}".format(value), ha="center", va="bottom", fontsize=8, rotation=90)
  for (position, value) in zip(positions + (barWidth / 2.0), macroF1s):
    # Annotate the Macro-F1 bar with a rotated label.
    axis.text(position, value + 0.012, "{:.3f}".format(value), ha="center", va="bottom", fontsize=8, rotation=90)
  # Configure the tick positions and names.
  axis.set_xticks(positions)
  # Rotate the names when the comparison grows wide.
  axis.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
  # Configure the axis limits, grid, and title.
  axis.set_ylim(0, 1.2)
  # Add a light y grid.
  axis.grid(axis="y", alpha=0.25)
  # Set the score label.
  axis.set_ylabel("Score")
  # Set the comparison title.
  axis.set_title("Fusion mechanisms vs. individual members (test split; gray = member, red = fusion)")
  # Add the metric legend.
  axis.legend(fontsize=9, loc="lower right")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotFusionWeights(weights, outputDirectory, fileName="FusionWeights.png", dpi=300):
  """
  Plot the resolved member fusion weights as a bar chart.

  Parameters:
    weights (dict): Member name to weight mapping.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Resolve the member display names.
  memberNames = list(weights.keys())
  # Resolve the member weight values.
  values = [float(weight) for weight in weights.values()]
  # Create the weight bar figure.
  figure, axis = plt.subplots(figsize=(7, 4.6))
  # Draw the member weight bars.
  axis.bar(range(len(memberNames)), values, color="tab:purple")
  # Annotate every weight bar.
  for (position, value) in enumerate(values):
    # Annotate the bar with its weight.
    axis.text(position, value + 0.01 * max(values + [0.05]), "{:.3f}".format(value), ha="center", fontsize=10)
  # Configure the tick positions and member labels.
  axis.set_xticks(range(len(memberNames)))
  # Assign the member names.
  axis.set_xticklabels(memberNames, fontsize=10)
  # Configure the grid, labels, and title.
  axis.grid(axis="y", alpha=0.25)
  # Set the weight label.
  axis.set_ylabel("Weight")
  # Set the weight title.
  axis.set_title("Resolved member fusion weights")
  # Set the y limit with headroom for the annotations.
  axis.set_ylim(0, max(values + [0.1]) * 1.2)
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotSEGateHeatmap(gateMatrix, memberNames, classNames, outputDirectory, fileName="SEGateHeatmap.png", dpi=300):
  """
  Plot the mean Squeeze-and-Excitation gates per member and class.

  Parameters:
    gateMatrix (numpy.ndarray): (M, K) mean gate matrix.
    memberNames (list): Member display names aligned with the rows.
    classNames (list): Class display names aligned with the columns.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Convert the gate matrix to a floating-point NumPy array.
  matrix = np.asarray(gateMatrix, dtype=np.float64)
  # Create the gate heatmap figure.
  figure, axis = plt.subplots(figsize=(1.3 * max(len(classNames), 1) + 2.4, 1.0 * max(len(memberNames), 1) + 1.6))
  # Draw the gate matrix as an image.
  image = axis.imshow(matrix, interpolation="nearest", cmap="viridis", vmin=0.0, vmax=1.0)
  # Attach the colorbar.
  figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
  # Annotate every gate cell.
  for rowIndex in range(matrix.shape[0]):
    for columnIndex in range(matrix.shape[1]):
      # Resolve the cell value.
      value = matrix[rowIndex, columnIndex]
      # Choose the annotation color from the cell magnitude.
      textColor = "white" if (value < 0.55) else "black"
      # Place the cell annotation.
      axis.text(columnIndex, rowIndex, "{:.3f}".format(value), ha="center", va="center", color=textColor, fontsize=9)
  # Configure the tick positions and labels.
  axis.set_xticks(range(len(classNames)))
  # Assign the class labels.
  axis.set_xticklabels(classNames, rotation=30, ha="right")
  # Resolve the member tick positions.
  axis.set_yticks(range(len(memberNames)))
  # Assign the member labels.
  axis.set_yticklabels(memberNames)
  # Set the axis labels and title.
  axis.set_xlabel("Class")
  axis.set_ylabel("Member")
  axis.set_title("Mean SE attention gates over member-class channels")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotFitCurve(fitHistory, outputDirectory, fileName="FitCurve.png", dpi=300):
  """
  Plot the loss and metric trajectory of one fitted fusion mechanism.

  Parameters:
    fitHistory (list[dict]): Per-iteration records with Epoch or Iteration,
      and Loss, Accuracy, MacroF1 keys as available.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path or None for an empty history.
  """
  # Guard against an empty fit history.
  if (not fitHistory):
    # Signal the absence of a plottable history.
    return None
  # Resolve the iteration axis key present in the records.
  iterationKey = "Epoch" if ("Epoch" in fitHistory[0]) else "Iteration"
  # Collect the iteration values.
  iterations = [record[iterationKey] for record in fitHistory]
  # Resolve the plottable metric keys present in the records.
  metricKeys = [key for key in ["Loss", "Accuracy", "MacroF1"] if (key in fitHistory[0])]
  # Guard against a history without plottable metrics.
  if (not metricKeys):
    # Signal the absence of a plottable history.
    return None
  # Create one panel per plottable metric.
  figure, axes = plt.subplots(1, len(metricKeys), figsize=(4.4 * len(metricKeys), 4.0), squeeze=False)
  # Iterate over every plottable metric panel.
  for (panelIndex, metricKey) in enumerate(metricKeys):
    # Collect this metric's values.
    values = [float(record[metricKey]) for record in fitHistory]
    # Draw the metric curve.
    axes[0][panelIndex].plot(iterations, values, marker="o", markersize=3, linewidth=1.4)
    # Configure the metric panel.
    axes[0][panelIndex].set_title(metricKey)
    # Set the iteration label.
    axes[0][panelIndex].set_xlabel(iterationKey)
    # Add a light grid.
    axes[0][panelIndex].grid(alpha=0.25)
  # Set the figure title.
  figure.suptitle("Fusion-mechanism fitting trajectory")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


def PlotAgreementMatrix(agreementMatrix, names, outputDirectory, fileName="MemberAgreementMatrix.png", dpi=300):
  """
  Plot the pairwise prediction-agreement matrix between fused members.

  Parameters:
    agreementMatrix (numpy.ndarray): (M, M) agreement rate matrix.
    names (list): Member display names aligned with the matrix.
    outputDirectory (str): Target directory for the artifact.
    fileName (str): Artifact file name.
    dpi (int): Output resolution.

  Returns:
    str: The written artifact path.
  """
  # Convert the agreement matrix to a floating-point NumPy array.
  matrix = np.asarray(agreementMatrix, dtype=np.float64)
  # Create the agreement heatmap figure.
  figure, axis = plt.subplots(figsize=(1.5 * max(len(names), 1) + 2.2, 1.5 * max(len(names), 1) + 1.4))
  # Draw the agreement matrix as an image.
  image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
  # Attach the colorbar.
  figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
  # Annotate every agreement cell.
  for rowIndex in range(matrix.shape[0]):
    for columnIndex in range(matrix.shape[1]):
      # Resolve the cell value.
      value = matrix[rowIndex, columnIndex]
      # Choose the annotation color from the cell magnitude.
      textColor = "white" if (value > 0.6) else "black"
      # Place the cell annotation.
      axis.text(columnIndex, rowIndex, "{:.3f}".format(value), ha="center", va="center", color=textColor, fontsize=9)
  # Configure the tick positions and labels.
  axis.set_xticks(range(len(names)))
  # Assign the member labels.
  axis.set_xticklabels(names, rotation=30, ha="right")
  # Resolve the member tick positions.
  axis.set_yticks(range(len(names)))
  # Assign the member labels.
  axis.set_yticklabels(names)
  # Set the axis labels and title.
  axis.set_xlabel("Member")
  axis.set_ylabel("Member")
  axis.set_title("Pairwise member prediction agreement (test split)")
  # Tighten the layout.
  figure.tight_layout()
  # Save and close the figure.
  return _SaveFigure(figure, outputDirectory, fileName, dpi=dpi)


# ==============================================================================
# EXECUTION TIMING, POWER, ENERGY, AND CO2 RESOURCE MONITOR.
# ==============================================================================


class ResourceMonitor:
  """
  Background sampler recording wall time, power, energy, and CO2 estimates.

  The sampler integrates instantaneous power readings over time into energy
  and keeps per-phase timing records. All readings land in a CSV log while
  the integrated summary is exported as one JSON profile.
  """

  def __init__(self, outputDirectory, config=None, logger=None, label="Run"):
    """
    Initialize the monitor without starting the sampling thread.

    Parameters:
      outputDirectory (str): Folder receiving ResourceLog.csv and
        ResourceProfile.json.
      config (dict or None): ResourceMonitoring section from config.pytorch.yaml.
      logger (logging.Logger or None): Logger for sampling diagnostics.
      label (str): Human-readable label naming the monitored run.
    """
    # Import the standard logging interface lazily.
    import logging

    # Resolve the configuration fallback.
    config = config or {}
    # Persist the monitored run label.
    self.label = label
    # Persist the output directory for the CSV log and JSON profile.
    self.outputDirectory = outputDirectory
    # Resolve the shared logger fallback.
    self.logger = logger or logging.getLogger("ViTProject")
    # Resolve the sampling interval in seconds.
    self.samplingIntervalSeconds = float(config.get("SamplingIntervalSeconds", 1.0))
    # Resolve the CPU thermal design power used for CPU energy estimation.
    self.cpuTdpWatts = float(config.get("CpuTdpWatts", 65.0))
    # Resolve the GPU thermal design power used when NVML is unavailable.
    self.gpuTdpWatts = float(config.get("GpuTdpWatts", 300.0))
    # Resolve the carbon intensity used for the CO2 estimate.
    self.co2PerKwhKg = float(config.get("Co2PerKwhKg", 0.4375))
    # Resolve the CSV log file name.
    self.logFileName = str(config.get("LogFileName", "ResourceLog.csv"))
    # Resolve the JSON profile file name.
    self.profileFileName = str(config.get("ProfileFileName", "ResourceProfile.json"))
    # Initialize the sampler thread handle.
    self.thread = None
    # Initialize the stop-request flag consumed by the sampler loop.
    self.stopRequested = threading.Event()
    # Initialize the phase timing bookkeeping state.
    self.phaseStarts = {}
    # Allocate the completed phase timing records.
    self.phaseRecords = {}
    # Initialize the power sample collector columns.
    self.sampleTimestamps = []
    # Initialize the CPU utilization sample collector.
    self.cpuUtilizationSamples = []
    # Initialize the CPU power sample collector.
    self.cpuPowerSamples = []
    # Initialize the GPU power sample collector.
    self.gpuPowerSamples = []
    # Initialize the used-RAM sample collector.
    self.ramUsedGibSamples = []
    # Initialize the accumulated CPU energy in joules.
    self.cpuEnergyJoules = 0.0
    # Initialize the accumulated GPU energy in joules.
    self.gpuEnergyJoules = 0.0
    # Initialize the previous sample timestamp for the integration.
    self.previousSampleTime = None
    # Resolve the psutil availability once.
    self.psutilAvailable = self._ProbePsutil()
    # Resolve the NVML handle and the GPU availability once.
    (self.nvmlHandle, self.gpuAvailable) = self._ProbeNvml()
    # Resolve the CSV log path inside the output directory.
    self.logPath = os.path.join(self.outputDirectory, self.logFileName)
    # Ensure the output directory exists before any write.
    os.makedirs(self.outputDirectory, exist_ok=True)

  def _ProbePsutil(self):
    """
    Probe the psutil availability and prime the CPU percent counter.

    Returns:
      bool: True when psutil is importable and CPU readings are available.
    """
    # Attempt the psutil import and the non-blocking prime call.
    try:
      # Import psutil lazily so the module loads without the dependency.
      import psutil

      # Prime the internal CPU-percent delta baseline once.
      psutil.cpu_percent(interval=None)
      # Signal the availability.
      return True
    except ImportError:
      # Warn once that CPU readings are unavailable.
      self.logger.warning("ResourceMonitor: psutil is not installed; CPU utilization and RAM readings are skipped.")
      # Signal the unavailability.
      return False

  def _ProbeNvml(self):
    """
    Probe the NVML handle and the CUDA device availability.

    Returns:
      tuple: (nvmlHandle or None, gpuAvailable bool).
    """
    # Import torch lazily for the CUDA availability probe.
    import torch

    # Resolve whether a CUDA device is visible.
    gpuAvailable = torch.cuda.is_available()
    # Return early when no GPU exists on the host.
    if (not gpuAvailable):
      # Signal that no GPU monitoring applies.
      return None, False
    # Attempt the NVML initialization for measured GPU power readings.
    try:
      # Import the NVML binding lazily.
      import pynvml

      # Initialize the NVML library.
      pynvml.nvmlInit()
      # Resolve the handle of the first visible device.
      handle = pynvml.nvmlDeviceGetHandleByIndex(0)
      # Probe one power reading to verify the interface works.
      pynvml.nvmlDeviceGetPowerUsage(handle)
      # Log the measured GPU power resolution.
      self.logger.info("ResourceMonitor: NVML power readings enabled for GPU 0.")
      # Signal the measured resolution.
      return handle, True
    except Exception:
      # Warn that GPU power falls back to the utilization-based estimate.
      self.logger.warning(
        "ResourceMonitor: NVML unavailable; GPU power is estimated from torch utilization and the configured {} W GPU TDP.".format(
          self.gpuTdpWatts))
      # Signal the estimated resolution.
      return None, True

  def _ReadGpuPowerWatts(self):
    """
    Read the instantaneous GPU power draw in watts.

    Returns:
      float or None: Measured or estimated GPU power in watts, or None when
      no GPU is available.
    """
    # Return None when no GPU exists on the host.
    if (not self.gpuAvailable):
      return None
    # Use the measured NVML reading whenever the handle resolved.
    if (self.nvmlHandle is not None):
      # Attempt the measured reading with a defensive fallback.
      try:
        # Import the NVML binding lazily.
        import pynvml

        # Read the power draw in milliwatts and convert to watts.
        return float(pynvml.nvmlDeviceGetPowerUsage(self.nvmlHandle)) / 1000.0
      except Exception:
        # Fall through to the estimated reading below.
        pass
    # Estimate the power from the torch utilization probe.
    import torch

    # Resolve the GPU utilization percentage through torch.
    utilization = torch.cuda.utilization(0)
    # Scale the utilization fraction by the configured GPU TDP.
    return (float(utilization) / 100.0) * self.gpuTdpWatts

  def _SampleOnce(self):
    """
    Collect one resource sample and integrate it into the energy totals.

    Returns:
      None
    """
    # Resolve the wall-clock sample timestamp.
    now = time.time()
    # Read the CPU utilization percentage when psutil is available.
    cpuUtilization = None
    # Read the used RAM in gibibytes when psutil is available.
    ramUsedGib = None
    # Guard the psutil readings behind the availability probe.
    if (self.psutilAvailable):
      # Import psutil lazily.
      import psutil

      # Read the non-blocking CPU utilization percentage.
      cpuUtilization = float(psutil.cpu_percent(interval=None))
      # Read the used RAM in gibibytes.
      ramUsedGib = float(psutil.virtual_memory().used) / (1024 ** 3)
    # Estimate the CPU power from the utilization fraction and the TDP.
    cpuPower = (cpuUtilization / 100.0) * self.cpuTdpWatts if (cpuUtilization is not None) else None
    # Read the instantaneous GPU power draw.
    gpuPower = self._ReadGpuPowerWatts()
    # Append the sample timestamp.
    self.sampleTimestamps.append(now)
    # Append the CPU utilization sample.
    self.cpuUtilizationSamples.append(cpuUtilization)
    # Append the CPU power sample.
    self.cpuPowerSamples.append(cpuPower)
    # Append the GPU power sample.
    self.gpuPowerSamples.append(gpuPower)
    # Append the used RAM sample.
    self.ramUsedGibSamples.append(ramUsedGib)
    # Integrate the power into energy on every sample after the first.
    if (self.previousSampleTime is not None):
      # Resolve the elapsed seconds since the previous sample.
      elapsed = max(now - self.previousSampleTime, 0.0)
      # Integrate the CPU power into the CPU energy accumulator.
      if (cpuPower is not None):
        # Accumulate the trapezoidal CPU energy contribution.
        self.cpuEnergyJoules += cpuPower * elapsed
      # Integrate the GPU power into the GPU energy accumulator.
      if (gpuPower is not None):
        # Accumulate the trapezoidal GPU energy contribution.
        self.gpuEnergyJoules += gpuPower * elapsed
    # Remember this sample timestamp for the next integration.
    self.previousSampleTime = now
    # Append one CSV row with the collected readings.
    with open(self.logPath, "a", encoding="utf-8") as handle:
      # Compose the CSV row from the readings.
      row = ",".join([
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "{:.3f}".format(cpuUtilization) if (cpuUtilization is not None) else "",
        "{:.3f}".format(cpuPower) if (cpuPower is not None) else "",
        "{:.3f}".format(gpuPower) if (gpuPower is not None) else "",
        "{:.3f}".format(ramUsedGib) if (ramUsedGib is not None) else "",
      ])
      # Write the CSV row.
      handle.write(row + "\n")

  def _SamplingLoop(self):
    """
    Run the sampling loop until the stop flag is raised.

    Returns:
      None
    """
    # Keep sampling until a stop is requested.
    while (not self.stopRequested.is_set()):
      # Collect one resource sample.
      self._SampleOnce()
      # Wait for the interval while remaining responsive to the stop flag.
      self.stopRequested.wait(self.samplingIntervalSeconds)

  def Start(self):
    """
    Start the background sampling thread and the total timer.

    Returns:
      ResourceMonitor: The started monitor for chaining.
    """
    # Resolve the run start timestamp.
    self.startTimestamp = time.time()
    # Write the CSV header row.
    with open(self.logPath, "w", encoding="utf-8") as handle:
      # Write the column header line.
      handle.write("Timestamp,CpuUtilizationPercent,CpuPowerWatts,GpuPowerWatts,RamUsedGiB\n")
    # Reset the integration state.
    self.previousSampleTime = None
    # Create and start the daemon sampler thread.
    self.thread = threading.Thread(target=self._SamplingLoop, daemon=True)
    # Start the sampler thread.
    self.thread.start()
    # Log the monitor startup with the resolved sensors.
    self.logger.info("ResourceMonitor [{}]: sampling every {:.2f}s (psutil CPU = {}, GPU = {}).".format(
      self.label, self.samplingIntervalSeconds, "on" if (self.psutilAvailable) else "off",
      "on" if (self.gpuAvailable) else "off"))
    # Return the started monitor for chaining.
    return self

  def Stop(self):
    """
    Stop the sampling thread and resolve the total monitored duration.

    Returns:
      float: Total monitored wall-clock duration in seconds.
    """
    # Guard against stopping an unstarted monitor.
    if (self.thread is None):
      # Return a zero duration for an unstarted monitor.
      return 0.0
    # Raise the stop flag consumed by the sampling loop.
    self.stopRequested.set()
    # Wait for the sampler thread to finish its final sample.
    self.thread.join(timeout=max(self.samplingIntervalSeconds * 3.0, 5.0))
    # Collect one final sample after the loop stopped.
    self._SampleOnce()
    # Resolve the total monitored duration in seconds.
    self.totalSeconds = time.time() - self.startTimestamp
    # Nullify the thread handle so the monitor cannot be stopped twice.
    self.thread = None
    # Return the total monitored duration.
    return self.totalSeconds

  def BeginPhase(self, phaseName):
    """
    Mark the start of one named execution phase.

    Parameters:
      phaseName (str): Phase name such as "Training" or "Evaluation".

    Returns:
      None
    """
    # Record the phase start timestamp.
    self.phaseStarts[phaseName] = time.time()

  def EndPhase(self, phaseName):
    """
    Mark the end of one named execution phase and store its duration.

    Parameters:
      phaseName (str): Phase name passed to the matching BeginPhase call.

    Returns:
      float or None: Phase duration in seconds, or None when unmatched.
    """
    # Resolve the matching phase start timestamp.
    startTimestamp = self.phaseStarts.pop(phaseName, None)
    # Guard against an unmatched phase end.
    if (startTimestamp is None):
      # Signal the unmatched phase end.
      return None
    # Resolve the phase duration in seconds.
    duration = time.time() - startTimestamp
    # Store the duration keyed by the phase name.
    self.phaseRecords[phaseName] = self.phaseRecords.get(phaseName, 0.0) + duration
    # Return the phase duration.
    return duration

  def BuildProfile(self):
    """
    Assemble the integrated resource profile dictionary.

    Returns:
      dict: CamelCase profile with totals, means, peaks, and phase timings.
    """
    # Resolve the sample count collected so far.
    sampleCount = len(self.sampleTimestamps)
    # Compute the guarded mean CPU utilization.
    meanCpuUtilization = (
      float(sum(value for value in self.cpuUtilizationSamples if (value is not None))) /
      max(len([value for value in self.cpuUtilizationSamples if (value is not None)]), 1)
      if (any(value is not None for value in self.cpuUtilizationSamples)) else None)
    # Compute the guarded mean GPU power.
    meanGpuPower = (
      float(sum(value for value in self.gpuPowerSamples if (value is not None))) /
      max(len([value for value in self.gpuPowerSamples if (value is not None)]), 1)
      if (any(value is not None for value in self.gpuPowerSamples)) else None)
    # Compute the guarded peak RAM usage.
    peakRamUsedGib = max((value for value in self.ramUsedGibSamples if (value is not None)), default=None)
    # Resolve the total energy in joules.
    totalEnergyJoules = self.cpuEnergyJoules + self.gpuEnergyJoules
    # Resolve the guarded total duration.
    totalSeconds = getattr(self, "totalSeconds", time.time() - getattr(self, "startTimestamp", time.time()))
    # Assemble the profile with CamelCase keys.
    return {
      "Label"                  : self.label,
      "TotalSeconds"           : round(totalSeconds, 3),
      "SampleCount"            : sampleCount,
      "SamplingIntervalSeconds": self.samplingIntervalSeconds,
      "MeanCpuUtilization"     : round(meanCpuUtilization, 3) if (meanCpuUtilization is not None) else None,
      "CpuEnergyJoules"        : round(self.cpuEnergyJoules, 3),
      "GpuEnergyJoules"        : round(self.gpuEnergyJoules, 3),
      "TotalEnergyJoules"      : round(totalEnergyJoules, 3),
      "TotalEnergyKwh"         : round(totalEnergyJoules / (1000.0 * 3600.0), 8),
      "Co2EstimateKg"          : round((totalEnergyJoules / (1000.0 * 3600.0)) * self.co2PerKwhKg, 8),
      "MeanGpuPowerWatts"      : round(meanGpuPower, 3) if (meanGpuPower is not None) else None,
      "MeanTotalPowerWatts"    : round(totalEnergyJoules / max(totalSeconds, 1e-9), 3),
      "PeakRamUsedGiB"         : round(peakRamUsedGib, 3) if (peakRamUsedGib is not None) else None,
      "CpuTdpWatts"            : self.cpuTdpWatts,
      "GpuTdpWatts"            : self.gpuTdpWatts,
      "Co2PerKwhKg"            : self.co2PerKwhKg,
      "GpuPowerSource"         : (
        "nvml" if (self.nvmlHandle is not None) else ("estimated" if (self.gpuAvailable) else "none")),
      "PhaseSeconds"           : {name: round(seconds, 3) for (name, seconds) in sorted(self.phaseRecords.items())},
    }

  def WriteProfile(self, profilePath=None):
    """
    Persist the integrated resource profile as a JSON artifact.

    Parameters:
      profilePath (str or None): Destination path; defaults to
        ``<outputDirectory>/<profileFileName>``.

    Returns:
      str: The written profile artifact path.
    """
    # Resolve the destination path fallback.
    resolvedPath = profilePath or os.path.join(self.outputDirectory, self.profileFileName)
    # Assemble the integrated profile.
    profile = self.BuildProfile()
    # Persist the profile as an indented JSON artifact.
    DumpJsonFile(resolvedPath, profile)
    # Return the written profile path.
    return resolvedPath

  def LogSummary(self):
    """
    Log a one-line human-readable resource summary.

    Returns:
      None
    """
    # Assemble the integrated profile.
    profile = self.BuildProfile()
    # Log the total time, energy, and CO2 estimate in one line.
    self.logger.info(
      "ResourceMonitor [{}]: total = {:.1f}s, CPU energy = {:.1f} J, GPU energy = {:.1f} J, mean total power = {:.1f} W, CO2 estimate = {:.4f} kg.".format(
        profile["Label"], profile["TotalSeconds"], profile["CpuEnergyJoules"], profile["GpuEnergyJoules"],
        profile["MeanTotalPowerWatts"], profile["Co2EstimateKg"]))


class PhaseTimer:
  """
  Context manager recording one named phase inside a ResourceMonitor.
  """

  def __init__(self, monitor, phaseName):
    """
    Bind the phase timer to one monitor and phase name.

    Parameters:
      monitor (ResourceMonitor): Monitor receiving the phase duration.
      phaseName (str): Name of the measured phase.
    """
    # Persist the monitored phase name.
    self.phaseName = phaseName
    # Persist the bound monitor instance.
    self.monitor = monitor

  def __enter__(self):
    """
    Enter the phase context and mark its start.

    Returns:
      PhaseTimer: The entered context for chaining.
    """
    # Mark the phase start when a monitor is bound.
    if (self.monitor is not None):
      # Begin the named phase.
      self.monitor.BeginPhase(self.phaseName)
    # Return the entered context.
    return self

  def __exit__(self, exceptionType, exceptionValue, traceback):
    """
    Exit the phase context and store its duration.

    Parameters:
      exceptionType (type or None): Exception class when the block raised.
      exceptionValue (Exception or None): Exception instance when raised.
      traceback (traceback or None): Exception traceback when raised.

    Returns:
      None
    """
    # Mark the phase end when a monitor is bound.
    if (self.monitor is not None):
      # End the named phase.
      self.monitor.EndPhase(self.phaseName)


# ==============================================================================
# UNIFIED SPLIT-INTERPRETATION EXPORTER SHARED BY EVERY EXPERIMENT TYPE.
# ==============================================================================


def WriteSplitInterpretation(
  probabilities,
  labels,
  filenames,
  classNames,
  splitName,
  experimentLabel,
  outputFolder,
  visualizationConfig=None,
  statisticsConfig=None,
  seed=123,
  predictionOverride=None,
):
  """
  Export the complete interpretation bundle of one experiment split.

  The bundle covers the shared pipeline artifacts (the HMB metrics JSON, the
  confusion-matrix PNG/CSV, the classification report, the detailed per-sample
  predictions CSV, and the HMB ROC figure) plus the probability-level extras
  of the model-zoo and fusion studies, all written with the same file names
  as the main pipeline's evaluation step.

  Parameters:
    probabilities (numpy.ndarray): (N, K) class probability matrix.
    labels (array-like): (N,) integer true labels.
    filenames (list): Sample file names in row order.
    classNames (list): Class display names aligned with class indices.
    splitName (str): Canonical split prefix ("Val", "Test", or "Train").
    experimentLabel (str): Display name of the exported experiment.
    outputFolder (str): Split folder receiving the bundle.
    visualizationConfig (dict or None): Visualization section from the
      configuration file.
    statisticsConfig (dict or None): StatisticalValidation section from the
      configuration file.
    seed (int): Bootstrap random seed.
    predictionOverride (array-like or None): Optional prediction override
      (used by fusion mechanisms whose fused predictions are not the argmax).

  Returns:
    dict: The split ranking record with CamelCase keys (Accuracy, MacroF1,
    RocAuc, BrierScore, ExpectedCalibrationError, SampleCount, PerClass,
    AccuracyBootstrap).
  """
  # Resolve the configuration sections with safe defaults.
  visualizationConfig = visualizationConfig or {}
  statisticsConfig = statisticsConfig or {}
  # Resolve the configured figure resolution (720 matches the pipeline).
  visualizationDpi = int(visualizationConfig.get("Dpi", 720))
  # Resolve the configured figure file extension.
  visualizationFormat = str(visualizationConfig.get("Format", "png"))
  # Convert the probability matrix to a NumPy array.
  probabilities = np.asarray(probabilities, dtype=np.float64)
  # Convert the labels to a NumPy integer array.
  labels = np.asarray(labels, dtype=np.int64)
  # Resolve the effective predictions (override or probability argmax).
  predictions = (np.asarray(predictionOverride, dtype=np.int64)
                 if (predictionOverride is not None) else probabilities.argmax(axis=1))
  # Resolve the number of classes from the probability matrix.
  numClasses = probabilities.shape[1]
  # Resolve the class display names with indexed fallbacks.
  targetNames = list(classNames) if (classNames) else ["Class{}".format(i) for i in range(numClasses)]
  # Ensure the split output folder exists.
  os.makedirs(outputFolder, exist_ok=True)

  # Compute the confusion matrix exactly as the pipeline evaluation does.
  confMatrix = confusion_matrix(labels, predictions)
  # Calculate the HMB performance metrics dictionary (includes the per-class
  # and the macro/micro/weighted averages) exactly as the pipeline does.
  pmMetrics = CalculatePerformanceMetrics(confMatrix, addWeightedAverage=True, addPerClass=True)
  # Compute the macro one-vs-rest AUC-ROC and AUPRC from the probabilities
  # exactly as the pipeline does, degrading to "N/A" on degenerate labels.
  try:
    # Compute the macro one-vs-rest ROC-AUC.
    aucRoc = roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
    # Compute the macro average precision.
    auprc = average_precision_score(labels, probabilities, average="macro")
    # Store both values inside the HMB metrics dictionary.
    pmMetrics["AUC_ROC_Macro"] = aucRoc
    pmMetrics["AUPRC_Macro"] = auprc
  except ValueError:
    # Record the degenerate-label fallback for both values.
    pmMetrics["AUC_ROC_Macro"] = "N/A"
    pmMetrics["AUPRC_Macro"] = "N/A"

  # Generate the detailed classification report with per-class metrics.
  classReport = classification_report(labels, predictions, target_names=targetNames, zero_division=0)

  # Plot the confusion matrix through the HMB helper with the pipeline style.
  PlotConfusionMatrix(
    cm=confMatrix,
    classes=targetNames,
    normalize=False,
    title="Confusion Matrix",
    display=False,
    save=True,
    fileName=os.path.join(outputFolder, "{}CM.png".format(splitName)),
    fontSize=12,
    annotate=True,
    figSize=(8, 6),
    colorbar=True,
    returnFig=False,
    dpi=visualizationDpi,
  )
  # Announce the confusion-matrix artifact.
  fprint(
    "{} confusion matrix saved to {}".format(experimentLabel, os.path.join(outputFolder, "{}CM.png".format(splitName))))

  # Plot the row-normalized confusion matrix as a probability-level extra.
  PlotConfusionMatrix(
    cm=confMatrix,
    classes=targetNames,
    normalize=True,
    title="Confusion Matrix (Normalized)",
    display=False,
    save=True,
    fileName=os.path.join(outputFolder, "{}ConfusionMatrixNormalized.png".format(splitName)),
    fontSize=12,
    annotate=True,
    figSize=(8, 6),
    colorbar=True,
    returnFig=False,
    dpi=visualizationDpi,
  )

  # Plot the ROC curves through the HMB helper with the pipeline style.
  try:
    # Render the one-vs-rest ROC figure from the probabilities.
    PlotROCAUCCurve(
      yTrue=labels,
      yPred=probabilities,
      classes=targetNames,
      areProbabilities=True,
      title="Receiver Operating Characteristic (ROC) Curve",
      figSize=(10, 8),
      display=False,
      save=True,
      fileName=os.path.join(outputFolder, "{}_ROC.png".format(splitName)),
      fontSize=15,
      plotDiagonal=True,
      annotateAUC=True,
      showLegend=True,
      returnFig=False,
      dpi=visualizationDpi,
    )
    # Announce the ROC artifact.
    fprint(
      "{} ROC curves saved to {}".format(experimentLabel, os.path.join(outputFolder, "{}_ROC.png".format(splitName))))
  except Exception:
    # Skip the ROC figure on degenerate label sets without failing the split.
    pass

  # Save the confusion matrix to a CSV file with the class names in the first
  # row and the first column, exactly as the pipeline does.
  with open(os.path.join(outputFolder, "{}CM.csv".format(splitName)), "w", newline="") as csvFile:
    # Create the CSV writer object.
    csvWriter = csv.writer(csvFile)
    # Write the header row with an empty corner and the class names.
    csvWriter.writerow([""] + targetNames)
    # Iterate through the confusion-matrix rows.
    for i, className in enumerate(targetNames):
      # Write one row with the row class name and the matrix values.
      csvWriter.writerow([className] + confMatrix[i].tolist())
  # Save the classification report to a text file exactly as the pipeline does.
  with open(os.path.join(outputFolder, "{}ClassificationReport.txt".format(splitName)), "w") as textFile:
    # Write the classification report text.
    textFile.write(classReport)
  # Compile the structured metrics dictionary exactly as the pipeline does.
  metrics = {
    **pmMetrics,
    "ConfusionMatrix"     : confMatrix.tolist(),
    "ClassificationReport": classReport,
    "Predictions"         : predictions.tolist(),
    "Labels"              : labels.tolist(),
  }
  # Store the metrics dictionary JSON exactly as the pipeline does.
  with open(os.path.join(outputFolder, "{}EvaluationMetrics.json".format(splitName)), "w") as jsonFile:
    # Dump the metrics dictionary with the HMB NumPy-aware encoder.
    import json

    # Serialize the metrics dictionary to the JSON file.
    jsonFile.write(json.dumps(metrics, indent=4, cls=NumpyEncoder))
  # Store the detailed per-sample predictions CSV exactly as the pipeline does.
  with open(os.path.join(outputFolder, "{}DetailedPredictions.csv".format(splitName)), "w", newline="") as csvFile:
    # Create the CSV writer object.
    csvWriter = csv.writer(csvFile)
    # Write the header row with the pipeline column names.
    csvWriter.writerow(["Split", "Index", "Actual", "Pred", "PredProb"])
    # Iterate through the predictions, labels, and probabilities.
    for idx, (actual, pred, predProb) in enumerate(zip(labels, predictions, probabilities)):
      # Write one row per sample with the probability vector.
      csvWriter.writerow([splitName, idx, int(actual), int(pred), predProb.tolist()])

  # Build the per-class metric records for the probability-level extras.
  perClassRecords = BuildPerClassReport(labels, predictions, numClasses, classNames=targetNames)
  # Build the calibration summary with the configured bin count.
  calibration = BuildCalibrationReport(
    probabilities, labels, numBins=int(statisticsConfig.get("CalibrationBins", 15)))
  # Resolve the bootstrap resample count.
  bootstrapSamples = int(statisticsConfig.get("BootstrapSamples", 10000))
  # Bootstrap the accuracy interval from the per-sample correctness vector.
  correctness = (labels == predictions).astype(float).tolist()
  # Compute the bootstrap accuracy interval.
  accuracyBootstrap = BootstrapConfidenceInterval(correctness, numSamples=bootstrapSamples, seed=seed)

  # Plot the per-class metric bars.
  PlotPerClassMetrics(perClassRecords, outputFolder,
                      fileName="{}PerClassMetrics.{}".format(splitName, visualizationFormat), dpi=visualizationDpi)
  # Plot the reliability diagram.
  PlotReliabilityDiagram(probabilities, labels, outputFolder,
                         fileName="{}ReliabilityDiagram.{}".format(splitName, visualizationFormat),
                         numBins=int(statisticsConfig.get("CalibrationBins", 15)), dpi=visualizationDpi)
  # Plot the one-vs-rest precision-recall curves.
  PlotPrecisionRecallCurves(probabilities, labels, targetNames, outputFolder,
                            fileName="{}PrecisionRecallCurves.{}".format(splitName, visualizationFormat),
                            dpi=visualizationDpi)
  # Plot the per-class score distributions.
  PlotScoreDistributions(probabilities, labels, targetNames, outputFolder,
                         fileName="{}ScoreDistributions.{}".format(splitName, visualizationFormat),
                         dpi=visualizationDpi)
  # Persist the per-class metric table as a CSV artifact.
  pd.DataFrame(perClassRecords).to_csv(os.path.join(outputFolder, "{}PerClassMetrics.csv".format(splitName)),
                                       index=False)
  # Export the misclassified samples sorted by descending confidence.
  misclassifiedIndices = np.where(predictions != labels)[0]
  # Build the misclassified-sample table.
  misclassifiedTable = {
    "Filename"  : [filenames[index] if (index < len(filenames)) else "Sample{}".format(index)
                   for index in misclassifiedIndices],
    "True"      : [targetNames[int(labels[index])] for index in misclassifiedIndices],
    "Pred"      : [targetNames[int(predictions[index])] for index in misclassifiedIndices],
    "Confidence": [float(probabilities[index].max()) for index in misclassifiedIndices],
  }
  # Extend the table with the full probability vector of every misjudged sample.
  for classIndex in range(numClasses):
    # Add one probability column per class.
    misclassifiedTable["Prob{}".format(classIndex)] = [
      float(probabilities[index, classIndex]) for index in misclassifiedIndices]
  # Persist the misclassified-sample table sorted by descending confidence.
  pd.DataFrame(misclassifiedTable).sort_values("Confidence", ascending=False).to_csv(
    os.path.join(outputFolder, "{}MisclassifiedSamples.csv".format(splitName)), index=False)

  # Persist the raw probability matrix as a NumPy binary artifact.
  SaveNumPyArray(os.path.join(outputFolder, "Probabilities.npy"), probabilities)
  # Persist the raw confusion matrix as a NumPy binary artifact.
  SaveNumPyArray(os.path.join(outputFolder, "ConfusionMatrix.npy"), confMatrix)
  # Assemble the fusion input contract table (Filename, True, Pred, ProbK).
  predictionTable = {"Filename": list(filenames) if (filenames) else ["Sample{}".format(i) for i in range(len(labels))],
                     "True"    : labels, "Pred": predictions}
  # Extend the table with one probability column per class.
  for classIndex in range(numClasses):
    # Add this class's probability column.
    predictionTable["Prob{}".format(classIndex)] = probabilities[:, classIndex]
  # Persist the fusion input contract table.
  pd.DataFrame(predictionTable).to_csv(os.path.join(outputFolder, "Predictions.csv"), index=False)

  # Resolve the canonical ranking metrics from the probabilities.
  accuracy = float(accuracy_score(labels, predictions))
  # Resolve the macro F1 from the predictions.
  macroF1 = float(f1_score(labels, predictions, average="macro", zero_division=0))
  # Resolve the macro one-vs-rest ROC-AUC with a degenerate-label guard.
  try:
    # Compute the macro ROC-AUC from the probabilities.
    rocAuc = float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro"))
  except ValueError:
    # Signal a missing ROC-AUC with None on degenerate labels.
    rocAuc = None
  # Compute the Brier score from the probabilities.
  brierScore = float(ComputeBrierScore(probabilities, labels))
  # Assemble the split ranking record with CamelCase keys.
  record = {
    "Accuracy"                : accuracy,
    "MacroF1"                 : macroF1,
    "RocAuc"                  : rocAuc,
    "BrierScore"              : brierScore,
    "ExpectedCalibrationError": calibration.get("ExpectedCalibrationError"),
    "SampleCount"             : int(len(labels)),
    "PerClass"                : perClassRecords,
    "AccuracyBootstrap"       : accuracyBootstrap,
  }
  # Persist the split ranking record JSON.
  DumpJsonFile(os.path.join(outputFolder, "{}Metrics.json".format(splitName)), record)
  # Persist the reusable evaluation state as a pickle for post-hoc plotting.
  SavePickleFile(os.path.join(outputFolder, "EvaluationState.p"), {
    "Split"            : splitName,
    "Experiment"       : experimentLabel,
    "ClassNames"       : targetNames,
    "Filenames"        : list(filenames) if (filenames) else None,
    "yTrue"            : labels,
    "yPred"            : predictions,
    "Probabilities"    : probabilities,
    "ConfusionMatrix"  : confMatrix,
    "Metrics"          : {"Accuracy": accuracy, "MacroF1": macroF1, "RocAuc": rocAuc},
    "PerClass"         : perClassRecords,
    "Calibration"      : calibration,
    "AccuracyBootstrap": accuracyBootstrap,
  })
  # Return the split ranking record to the caller.
  return record


# ==============================================================================
# MODEL-ZOO STUDY ENGINE (ONE COMPLETE INDIVIDUAL EXPERIMENT PER ARCHITECTURE).
# ==============================================================================


def ResolveEffectiveImageSize(modelName, imageSize):
  """
  Resolve the model-specific effective input size used by the main pipeline.

  Parameters:
    modelName (str): Architecture name from the configuration.
    imageSize (int): Configured base input image size.

  Returns:
    int: The effective input image size for the architecture.
  """
  # Mirror the effective-image-size overrides of the main pipeline.
  if (modelName == "SwinTransformerV2"):
    # SwinTransformerV2 requires a 256 x 256 input.
    return 256
  # SwinTransformerLarge384 requires a 384 x 384 input.
  if (modelName == "SwinTransformerLarge384"):
    # Return the 384 input size.
    return 384
  # EVA02Large requires a 448 x 448 input.
  if (modelName == "EVA02Large"):
    # Return the 448 input size.
    return 448
  # Every other architecture uses the configured base size.
  return imageSize


def ResolveZooModels(config, zooConfig, modelOverride=None):
  """
  Resolve the ordered list of zoo model names for the study.

  The precedence is the CLI override, then the optional ``ModelZoo.Models``
  list, then the existing ``ModelName`` configuration key of the main
  pipeline, so the zoo reuses the same architecture list as the training
  grid unless it is explicitly overridden.

  Parameters:
    config (dict): The complete parsed configuration dictionary.
    zooConfig (dict): ModelZoo section from the configuration file.
    modelOverride (list or None): CLI-provided model name list.

  Returns:
    list[str]: The resolved zoo model names.
  """
  # Prefer the CLI override when it carries at least one name.
  if (modelOverride):
    # Return the stripped non-empty override names.
    return [str(name).strip() for name in modelOverride if (str(name).strip())]
  # Prefer the optional ModelZoo override when it carries at least one name.
  configured = [str(name) for name in zooConfig.get("Models", []) if (str(name).strip())]
  # Return the ModelZoo override when present.
  if (configured):
    # Return the configured zoo model names.
    return configured
  # Fall back to the existing ModelName key of the main configuration.
  modelNames = config.get("ModelName", [])
  # Normalize a single string into a list.
  modelNames = [modelNames] if (isinstance(modelNames, str)) else list(modelNames)
  # Guard against an empty resolution.
  if (not modelNames):
    # Raise an actionable configuration error.
    raise ValueError("No zoo models resolved: set ModelName or ModelZoo.Models, or pass --models.")
  # Return the inherited architecture list.
  return [str(name) for name in modelNames]


def ResolveZooProtocol(config, zooConfig):
  """
  Resolve the shared training protocol applied identically to every zoo model.

  Every hyperparameter comes from the top-level configuration (exactly what
  the main pipeline reads) unless the ModelZoo section overrides it, which
  guarantees the identical-protocol fair comparison across architectures.

  Parameters:
    config (dict): The complete parsed configuration dictionary.
    zooConfig (dict): ModelZoo section from the configuration file.

  Returns:
    dict: The resolved shared-protocol dictionary with CamelCase keys.
  """
  # Resolve the configured optimizer list.
  optimizers = config.get("Optimizer", "Adam")
  # Normalize a single optimizer string into a list.
  optimizers = [optimizers] if (isinstance(optimizers, str)) else list(optimizers)
  # Resolve the configured loss list.
  lossFunctions = config.get("LossFunction", "CrossEntropy")
  # Normalize a single loss name into a list.
  lossFunctions = [lossFunctions] if (isinstance(lossFunctions, str)) else list(lossFunctions)
  # Resolve the dataset split settings from the optional DataSplit section.
  dataSplitConfig = config.get("DataSplit", {}) or {}
  # Assemble the shared protocol with ModelZoo overrides taking precedence.
  protocol = {
    "OptimizerName"            : str(zooConfig.get("OptimizerName", None) or optimizers[0]),
    "LossFunction"             : str(zooConfig.get("LossFunction", None) or lossFunctions[0]),
    "NumEpochs"                : int(zooConfig.get("NumEpochs", None) or config.get("NumEpochs", 50)),
    "BatchSize"                : int(zooConfig.get("BatchSize", None) or config.get("BatchSize", 16)),
    "ImageSize"                : int(zooConfig.get("ImageSize", None) or config.get("ImageSize", 224)),
    "LearningRate"             : float(zooConfig.get("LearningRate", None) or config.get("LearningRate", 1e-4)),
    "Patience"                 : int(zooConfig.get("Patience", None) or config.get("Patience", 25)),
    "Scheduler"                : str(zooConfig.get("Scheduler", None) or config.get("Scheduler", "None")),
    "Device"                   : str(zooConfig.get("Device", None) or config.get("Device", "auto")),
    "UseAmp"                   : bool(config.get("UseAmp", False)),
    "AccumulationSteps"        : int(config.get("AccumulationSteps", 1)),
    "UseEma"                   : bool(config.get("UseEma", False)),
    "UseMixup"                 : bool(config.get("UseMixup", False)),
    "MixupAlpha"               : float(config.get("MixupAlpha", 0.2)),
    "CutmixAlpha"              : float(config.get("CutmixAlpha", 1.0)),
    "LabelSmoothing"           : float(config.get("LabelSmoothing", 0.0)),
    "UseAugmentation"          : bool(config.get("UseAugmentation", True)),
    "UseStainJitter"           : bool(config.get("UseStainJitter", False)),
    "UseBackgroundRemoval"     : bool(config.get("UseBackgroundRemoval", False)),
    "UseColorDeconvolution"    : bool(config.get("UseColorDeconvolution", False)),
    "UseTopoWassersteinLoss"   : bool(config.get("UseTopoWassersteinLoss", False)),
    "Epsilon"                  : float(config.get("Epsilon", 0.1)),
    "LambdaTopo"               : float(config.get("LambdaTopo", 0.1)),
    "LambdaContrastive"        : float(config.get("LambdaContrastive", 0.1)),
    "UsePretrainedCustomModels": bool(config.get("UsePretrainedCustomModels", False)),
    "PretrainedModelName"      : str(config.get("PretrainedModelName", "vit_base_patch16_224")),
    "SplitRatio"               : tuple(dataSplitConfig.get("Ratio", [0.8, 0.1, 0.1])),
    "SplitSeed"                : int(dataSplitConfig.get("Seed", 1337)),
  }
  # Return the resolved shared protocol dictionary.
  return protocol


def ResolveStudyResultsRoot(config):
  """
  Resolve the root folder receiving the zoo and fusion study folders.

  The default places the studies next to the main pipeline's experiment
  folders (the parent of the configured OutputDir), and
  ``Project.ResultsRoot`` overrides it explicitly.

  Parameters:
    config (dict): The complete parsed configuration dictionary.

  Returns:
    str: The resolved results root directory.
  """
  # Prefer the explicit Project.ResultsRoot override when configured.
  explicitRoot = config.get("Project", {}).get("ResultsRoot", None)
  # Return the explicit root when present.
  if (explicitRoot):
    # Return the explicitly configured root.
    return str(explicitRoot)
  # Derive the default root from the main pipeline's OutputDir convention.
  outputDir = str(config.get("OutputDir", "Results"))
  # Resolve the parent of the configured output directory.
  return str(os.path.dirname(os.path.abspath(outputDir)))


def ResolveStatisticsSeed(config):
  """
  Resolve the bootstrap seed shared by the zoo and fusion statistics.

  The seed defaults to the first entry of the existing ``Seeds``
  configuration key so the bootstrap intervals stay tied to the configured
  trial seeds, and ``Project.RandomSeed`` overrides it explicitly.

  Parameters:
    config (dict): The complete parsed configuration dictionary.

  Returns:
    int: The resolved statistical seed.
  """
  # Resolve the explicit Project.RandomSeed override when configured.
  explicitSeed = config.get("Project", {}).get("RandomSeed", None)
  # Return the explicit seed when present.
  if (explicitSeed is not None):
    # Return the explicitly configured seed.
    return int(explicitSeed)
  # Fall back to the first existing Seeds entry.
  seeds = config.get("Seeds", [42]) or [42]
  # Normalize a single integer seed into a list.
  seeds = [seeds] if (isinstance(seeds, int)) else list(seeds)
  # Return the first configured seed.
  return int(seeds[0])


def RebuildInferenceModel(modelName, numClasses, device, effectiveImageSize, targetChannels, checkpointPath, protocol):
  """
  Rebuild one zoo architecture and load its trained checkpoint for inference.

  The rebuild mirrors the main pipeline's model construction exactly
  (architecture, input-channel adaptation), then loads the persisted
  checkpoint through the same HMB loader used by the base pipeline.

  Parameters:
    modelName (str): Architecture name from the configuration.
    numClasses (int): Number of dataset classes.
    device (str): Target inference device.
    effectiveImageSize (int): Model-specific effective input size.
    targetChannels (int): Dataset input channel count.
    checkpointPath (str): Path of the persisted model checkpoint.
    protocol (dict): The resolved shared-protocol dictionary.

  Returns:
    tuple: (model, secondaryModel) ready for evaluation.
  """
  # Rebuild the architecture without pretrained weight initialization; the
  # checkpoint supplies every trained weight, so no download is triggered.
  model, secondaryModel = BuildViTModel(
    modelName=modelName,
    numClasses=numClasses,
    device=device,
    imageSize=effectiveImageSize,
    usePretrainedCustomModels=False,
    pretrainedModelName=protocol.get("PretrainedModelName", "vit_base_patch16_224"),
  )
  # Adapt the first convolution to the dataset channel count exactly as the pipeline.
  model = AdaptModelInputChannels(model, targetChannels)
  # Move the rebuilt model to the inference device.
  model = model.to(device)
  # Load the trained checkpoint through the shared HMB loader.
  model = LoadModel(model, filename=str(checkpointPath), device=device)
  # Switch the model into evaluation mode.
  model.eval()
  # Return the rebuilt model and its optional secondary (CLIP) encoder.
  return model, secondaryModel


def CollectSplitProbabilities(model, dataLoader, device, secondaryModel=None):
  """
  Run one deterministic inference pass and collect the prediction probabilities.

  The pass mirrors the main pipeline's evaluation loop exactly: CLIP inputs
  are sliced to three channels and encoded by the frozen secondary model,
  model outputs are softmaxed into class probabilities, and sample order
  follows the dataset order (validation and test loaders never shuffle).

  Parameters:
    model (torch.nn.Module): Trained model in evaluation mode.
    dataLoader (DataLoader): Split loader with deterministic ordering.
    device (str): Target inference device.
    secondaryModel (torch.nn.Module or None): Frozen CLIP encoder when used.

  Returns:
    tuple: (probabilities (N, K) ndarray, labels (N,) ndarray,
    filenames list[str]).
  """
  # Allocate the probability, label, and filename collectors.
  allProbabilities = []
  # Allocate the label collector.
  allLabels = []
  # Allocate the filename collector.
  allFilenames = []
  # Resolve the dataset filenames in dataset order.
  allFilenames = list(getattr(dataLoader.dataset, "filenames", []))
  # Disable gradient computation for the inference pass.
  with torch.no_grad():
    # Wrap the loader in a progress bar.
    progressBar = tqdm(dataLoader, desc="Collecting probabilities", leave=False)
    # Iterate every batch of the split.
    for inputs, labels in progressBar:
      # Move the inputs to the inference device.
      inputs = inputs.to(device)
      # Check whether the frozen CLIP encoder path is active.
      if (secondaryModel is not None):
        # CLIP strictly requires three channels; slice the input when needed.
        clipInputs = inputs[:, :3, :, :] if (inputs.shape[1] > 3) else inputs
        # Encode the batch through the frozen CLIP visual encoder.
        features = secondaryModel.encode_image(clipInputs).float()
        # Forward the encoded features through the classification head.
        outputsTuple = model(features)
      else:
        # Forward the raw input batch through the model.
        outputsTuple = model(inputs)
      # Unpack the logits from a FeatureExtractorWrapper tuple when needed.
      outputs = outputsTuple[0] if (isinstance(outputsTuple, tuple)) else outputsTuple
      # Softmax the logits into class probabilities.
      probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
      # Accumulate the batch probabilities.
      allProbabilities.extend(probabilities)
      # Accumulate the batch labels.
      allLabels.extend(labels.numpy())
  # Assemble the full probability matrix and label vector.
  return np.asarray(allProbabilities, dtype=np.float64), np.asarray(allLabels, dtype=np.int64), allFilenames


class PerModelLogHandler:
  """
  Context manager mirroring the study logger into one model's own log file.

  The handler gives every individual model experiment its own persistent
  ExecutionLog.log inside its experiment folder while the study-level
  execution.log continues to receive every record.
  """

  def __init__(self, logger, modelFolder):
    """
    Bind the per-model log handler to the shared study logger.

    Parameters:
      logger (logging.Logger): Shared study logger.
      modelFolder (str): Model experiment folder receiving ExecutionLog.log.
    """
    # Persist the bound shared logger.
    self.logger = logger
    # Resolve the per-model log file path.
    self.logFilePath = os.path.join(modelFolder, "ExecutionLog.log")
    # Initialize the file handler handle.
    self.fileHandler = None

  def __enter__(self):
    """
    Attach the per-model file handler to the shared logger.

    Returns:
      PerModelLogHandler: The entered context for chaining.
    """
    # Build the per-model file handler at DEBUG level.
    self.fileHandler = logging.FileHandler(self.logFilePath, encoding="utf-8")
    # Assign the file threshold level.
    self.fileHandler.setLevel(logging.DEBUG)
    # Reuse the study formatter for a uniform record layout.
    self.fileHandler.setFormatter(self.logger.handlers[0].formatter if (self.logger.handlers) else
                                  logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
    # Register the handler on the shared logger.
    self.logger.addHandler(self.fileHandler)
    # Return the entered context.
    return self

  def __exit__(self, exceptionType, exceptionValue, traceback):
    """
    Detach the per-model file handler from the shared logger.

    Parameters:
      exceptionType (type or None): Exception class when the block raised.
      exceptionValue (Exception or None): Exception instance when raised.
      traceback (traceback or None): Exception traceback when raised.

    Returns:
      None
    """
    # Remove the handler only when it was attached.
    if (self.fileHandler is not None):
      # Detach the file handler from the shared logger.
      self.logger.removeHandler(self.fileHandler)
      # Close the underlying file handle.
      self.fileHandler.close()
      # Reset the file handler handle.
      self.fileHandler = None


def RunIndividualModelExperiment(config, protocol, modelName, modelFolder, zooSeed, logger, options=None):
  """
  Execute one complete individual model experiment inside the zoo study.

  The experiment reuses the main pipeline end to end (training, checkpoint,
  history plots, per-split pipeline artifacts), then adds the probability
  export through the unified interpretation exporter (the same split bundle
  as the main pipeline's evaluation step plus the probability-level extras),
  the per-model resource profile, and the per-model run report. The model is
  wrapped by its own per-model log file and its own resource monitor.

  Parameters:
    config (dict): The complete parsed configuration dictionary.
    protocol (dict): The resolved shared-protocol dictionary.
    modelName (str): Architecture name of this individual experiment.
    modelFolder (str): Experiment folder owned by this model.
    zooSeed (int): Shared trial seed of the study.
    logger (logging.Logger): Shared study logger.
    options (dict or None): Branch toggles with CamelCase keys
      ("ResourceMonitoring").

  Returns:
    dict: The per-model run report dictionary.
  """
  # Resolve the branch options with safe defaults.
  options = options or {}
  # Resolve the resource monitoring flag.
  resourceMonitoringEnabled = options.get("ResourceMonitoring", True)
  # Seed every generator for the reproducible individual run.
  SeedEverything(zooSeed)
  # Clear the CUDA cache before starting a new individual experiment.
  if (torch.cuda.is_available()):
    # Empty the CUDA cache.
    torch.cuda.empty_cache()
  # Resolve the study-level statistical seed for the bootstrap intervals.
  statisticsSeed = ResolveStatisticsSeed(config)
  # Allocate the per-model resource monitor.
  resourceMonitor = None
  # Start the monitor when the branch is enabled.
  if (resourceMonitoringEnabled):
    # Construct the monitor writing into the model folder.
    resourceMonitor = ResourceMonitor(
      modelFolder, config=config.get("ResourceMonitoring", {}), logger=logger, label=modelName)
    # Start the background sampling thread.
    resourceMonitor.Start()
  # Wrap the whole individual experiment in its own per-model log file.
  with PerModelLogHandler(logger, modelFolder):
    # Log the individual experiment header.
    logger.info("=== Individual experiment '{}': identical shared protocol (seed {}, optimizer {}, loss {}) ===".format(
      modelName, zooSeed, protocol["OptimizerName"], protocol["LossFunction"]))
    # Mark the training phase for the resource monitor.
    if (resourceMonitor is not None):
      # Begin the named training phase.
      resourceMonitor.BeginPhase("Training")
    # Execute the complete main-pipeline training run into the model folder.
    RunCompletePipeline(
      dataDir=config.get("DataDir", "./data"),
      outputDir=modelFolder,
      modelName=modelName,
      numEpochs=protocol["NumEpochs"],
      batchSize=protocol["BatchSize"],
      imageSize=protocol["ImageSize"],
      learningRate=protocol["LearningRate"],
      devicePref=protocol["Device"],
      patience=protocol["Patience"],
      optimizerName=protocol["OptimizerName"],
      useAmp=protocol["UseAmp"],
      accumulationSteps=protocol["AccumulationSteps"],
      useEma=protocol["UseEma"],
      useMixup=protocol["UseMixup"],
      mixupAlpha=protocol["MixupAlpha"],
      cutmixAlpha=protocol["CutmixAlpha"],
      lossFunction=protocol["LossFunction"],
      labelSmoothing=protocol["LabelSmoothing"],
      schedulerName=protocol["Scheduler"],
      useAugmentation=protocol["UseAugmentation"],
      useStainJitter=protocol["UseStainJitter"],
      useBackgroundRemoval=protocol["UseBackgroundRemoval"],
      useColorDeconvolution=protocol["UseColorDeconvolution"],
      useTopoWassersteinLoss=protocol["UseTopoWassersteinLoss"],
      epsilon=protocol["Epsilon"],
      lambdaTopo=protocol["LambdaTopo"],
      lambdaContrastive=protocol["LambdaContrastive"],
      usePretrainedCustomModels=protocol["UsePretrainedCustomModels"],
      pretrainedModelName=protocol["PretrainedModelName"],
      splitRatio=protocol["SplitRatio"],
      splitSeed=protocol["SplitSeed"],
    )
    # Close the training phase for the resource monitor.
    if (resourceMonitor is not None):
      # End the named training phase.
      resourceMonitor.EndPhase("Training")
    # Resolve the trained checkpoint path produced by the main pipeline.
    checkpointPath = os.path.join(modelFolder, "FinalModel.pt")
    # Guard against a missing checkpoint artifact.
    if (not os.path.isfile(checkpointPath)):
      # Raise an actionable missing-checkpoint error.
      raise FileNotFoundError(
        "The main pipeline produced no checkpoint at '{}'. Inspect the training log of '{}'.".format(
          checkpointPath, modelName))
    # Mark the probability-export phase for the resource monitor.
    if (resourceMonitor is not None):
      # Begin the named probability-export phase.
      resourceMonitor.BeginPhase("ProbabilityExport")
    # Resolve the model-specific effective image size.
    effectiveImageSize = ResolveEffectiveImageSize(modelName, protocol["ImageSize"])
    # Rebuild the deterministic data pipeline with the effective image size.
    pipeline = PyTorchFolderBasedDataPipeline(
      dataDir=config.get("DataDir", "./data"),
      batchSize=protocol["BatchSize"],
      imageSize=effectiveImageSize,
      useAugmentation=protocol["UseAugmentation"],
      useStainJitter=protocol["UseStainJitter"],
      useBackgroundRemoval=protocol["UseBackgroundRemoval"],
      useColorDeconvolution=protocol["UseColorDeconvolution"],
      splitRatio=protocol["SplitRatio"],
      splitSeed=protocol["SplitSeed"],
    )
    # Mirror the pipeline's split fallbacks so the probability export always
    # has a validation and a test loader (validation falls back to test,
    # then test falls back to validation).
    if (pipeline.val is None):
      # Log the validation fallback loudly.
      logger.warning(
        "Individual '{}': validation loader not found. Using the testing loader for validation.".format(modelName))
      # Assign the test loader to the validation loader.
      pipeline.val = pipeline.test
    # Guard against the both-missing case with an actionable error.
    if (pipeline.test is None):
      # Assign the validation loader to the test loader when present.
      pipeline.test = pipeline.val
    # Raise an actionable error when neither split loader resolved.
    if ((pipeline.val is None) or (pipeline.test is None)):
      # Raise the missing-splits error naming the dataset root.
      raise FileNotFoundError(
        "No validation or test split found under '{}'. The model-zoo study requires a val/ or test/ folder.".format(
          config.get("DataDir", "./data")))
    # Resolve the dataset class names and class count.
    classNames = list(pipeline.classNames)
    # Resolve the dataset class count.
    numClasses = len(classNames)
    # Resolve the inference device exactly as the main pipeline does.
    device = ("cuda" if (torch.cuda.is_available()) else "cpu") if (protocol["Device"] == "auto") else protocol[
      "Device"]
    # Peek one batch of the deterministic validation split for the channel count.
    sampleInputs, _ = next(iter(pipeline.val if (pipeline.val is not None) else pipeline.test))
    # Resolve the dataset input channel count.
    targetChannels = int(sampleInputs.shape[1])
    # Rebuild the architecture and load the trained checkpoint.
    model, secondaryModel = RebuildInferenceModel(
      modelName, numClasses, device, effectiveImageSize, targetChannels, checkpointPath, protocol)
    # Close the probability-export phase for the resource monitor.
    if (resourceMonitor is not None):
      # End the named probability-export phase.
      resourceMonitor.EndPhase("ProbabilityExport")
    # Mark the evaluation phase for the resource monitor.
    if (resourceMonitor is not None):
      # Begin the named evaluation phase.
      resourceMonitor.BeginPhase("Evaluation")
    # Allocate the per-split report dictionary.
    splitReports = {}
    # Iterate the exported splits with their canonical names.
    for (splitName, loader) in [("Val", pipeline.val), ("Test", pipeline.test)]:
      # Skip the split when its loader is absent.
      if (loader is None):
        # Continue with the next split.
        continue
      # Resolve the split output folder inside the model folder.
      splitFolder = os.path.join(modelFolder, splitName)
      # Create the split folder when needed.
      os.makedirs(splitFolder, exist_ok=True)
      # Collect the deterministic prediction probabilities of this split.
      probabilities, labels, filenames = CollectSplitProbabilities(model, loader, device, secondaryModel)
      # Export the complete unified interpretation bundle of this split
      # (the same artifact set as the main pipeline's evaluation step plus
      # the probability-level extras).
      splitReports[splitName] = WriteSplitInterpretation(
        probabilities, labels, filenames, classNames, splitName, modelName, splitFolder,
        config.get("Visualization", {}), config.get("StatisticalValidation", {}), statisticsSeed)
      # Log the split summary line.
      logger.info("Individual '{}': {} accuracy = {:.4f}, Macro-F1 = {:.4f}, ROC-AUC = {}.".format(
        modelName, splitName, splitReports[splitName]["Accuracy"], splitReports[splitName]["MacroF1"],
        "{:.4f}".format(splitReports[splitName]["RocAuc"]) if (
          splitReports[splitName]["RocAuc"] is not None) else "n/a"))
    # Close the evaluation phase for the resource monitor.
    if (resourceMonitor is not None):
      # End the named evaluation phase.
      resourceMonitor.EndPhase("Evaluation")
    # Free the model and the CUDA cache before the next individual experiment.
    del model
    # Clear the CUDA cache after the individual experiment.
    if (torch.cuda.is_available()):
      # Empty the CUDA cache.
      torch.cuda.empty_cache()
    # Resolve the integrated resource profile.
    resourceProfile = None
    # Stop the monitor and persist its profile when enabled.
    if (resourceMonitor is not None):
      # Stop the background sampling thread.
      resourceMonitor.Stop()
      # Persist the integrated resource profile.
      resourceMonitor.WriteProfile()
      # Log the one-line resource summary.
      resourceMonitor.LogSummary()
      # Resolve the profile dictionary for the run report.
      resourceProfile = resourceMonitor.BuildProfile()
    # Resolve the persisted checkpoint size in bytes.
    checkpointBytes = int(os.path.getsize(checkpointPath))
    # Load the raw checkpoint dictionary on the CPU.
    checkpointDict = LoadPyTorchDict(checkpointPath, device="cpu")
    # Resolve the nested state dictionary key.
    nestedKey = "ModelStateDict" if ("ModelStateDict" in checkpointDict) else "model_state_dict"
    # Rebuild a lightweight parameter-count estimator from the state dict.
    parameterCount = int(sum(np.prod(value.shape) for value in checkpointDict[nestedKey].values()
                             if (hasattr(value, "shape"))))
    # Assemble the per-model run report dictionary.
    runReport = {
      "Model"          : modelName,
      "Seed"           : zooSeed,
      "Protocol"       : protocol,
      "ClassNames"     : classNames,
      "ParameterCount" : parameterCount,
      "CheckpointBytes": checkpointBytes,
      "SplitReports"   : splitReports,
      "ResourceProfile": resourceProfile,
    }
    # Persist the per-model run report JSON.
    DumpJsonFile(os.path.join(modelFolder, "ZooRunReport.json"), runReport)
    # Copy the full configuration for the echo.
    configEcho = copy.deepcopy(config)
    # Point the echo at this model's resolved protocol.
    configEcho["ModelName"] = modelName
    # Record the resolved optimizer in the echo.
    configEcho["Optimizer"] = protocol["OptimizerName"]
    # Record the resolved loss function in the echo.
    configEcho["LossFunction"] = protocol["LossFunction"]
    # Record the resolved seed in the echo.
    configEcho["Seed"] = zooSeed
    # Persist the per-model configuration echo.
    with open(os.path.join(modelFolder, "ConfigUsed.yaml"), "w") as handle:
      # Dump the echo configuration to the YAML file.
      yaml.dump(configEcho, handle)
  # Shut down the per-model data pipeline to stop its persistent workers before returning.
  pipeline.Shutdown()
  # Return the per-model run report dictionary.
  return runReport


def LoadSplitPredictions(zooFolder, modelName, splitName):
  """
  Load one model's persisted split predictions from the zoo folder.

  Parameters:
    zooFolder (str): Root folder of the model-zoo study.
    modelName (str): Run label of one zoo model.
    splitName (str): Split folder name ("Val" or "Test").

  Returns:
    pandas.DataFrame or None: The predictions frame, or None when absent.
  """
  # Resolve the model's split predictions path.
  predictionPath = os.path.join(zooFolder, modelName, splitName, "Predictions.csv")
  # Return None when the artifact does not exist.
  if (not os.path.isfile(predictionPath)):
    # Signal the missing artifact.
    return None
  # Load and return the predictions frame.
  return pd.read_csv(predictionPath)


def BuildZooRanking(zooFolder, modelNames, selectionMetric, topK, logger, bootstrapSamples, seed):
  """
  Rank the finished zoo models by the configured probability-derived metric.

  Parameters:
    zooFolder (str): Root folder of the model-zoo study.
    modelNames (list[str]): Zoo model names in run order.
    selectionMetric (str): Ranking metric key ("TestAccuracy",
      "TestMacroF1", or "TestRocAuc").
    topK (int): Number of top models selected for the fusion study.
    logger (logging.Logger): Logger for ranking diagnostics.
    bootstrapSamples (int): Bootstrap resample count for the ranking
      intervals.
    seed (int): Bootstrap random seed.

  Returns:
    tuple: (rankingRecords list[dict], topModelNames list[str]).
  """
  # Allocate the ranking record list.
  rankingRecords = []
  # Iterate over every zoo model in run order.
  for modelName in modelNames:
    # Load the model's run report from its experiment folder.
    reportPath = os.path.join(zooFolder, modelName, "ZooRunReport.json")
    # Guard against a missing run report.
    if (not os.path.isfile(reportPath)):
      # Log the missing report loudly.
      logger.warning("Zoo ranking: no run report for '{}'; the model is skipped.".format(modelName))
      # Continue with the next zoo model.
      continue
    # Load the run report JSON from disk.
    runReport = ReadJsonFile(reportPath)
    # Resolve the model's test split report.
    testReport = runReport.get("SplitReports", {}).get("Test", {})
    # Guard against a malformed test report.
    if (not testReport):
      # Log the malformed report loudly.
      logger.warning(
        "Zoo ranking: run report of '{}' carries no Test split report; the model is skipped.".format(modelName))
      # Continue with the next zoo model.
      continue
    # Load the model's test predictions for the correctness vector.
    predictionFrame = LoadSplitPredictions(zooFolder, modelName, "Test")
    # Bootstrap the test accuracy interval from the per-sample correctness.
    accuracyBootstrap = None
    # Proceed only with a usable predictions frame.
    if (predictionFrame is not None):
      # Compute the per-sample correctness indicator vector.
      correctness = (predictionFrame["True"] == predictionFrame["Pred"]).astype(float).tolist()
      # Bootstrap the test accuracy interval.
      accuracyBootstrap = BootstrapConfidenceInterval(correctness, numSamples=bootstrapSamples, seed=seed)
    # Resolve the model's resource profile when present.
    resourceProfile = runReport.get("ResourceProfile") or {}
    # Assemble the flat ranking record with CamelCase keys.
    rankingRecords.append({
      "Model"                : modelName,
      "TestAccuracy"         : testReport.get("Accuracy"),
      "TestMacroF1"          : testReport.get("MacroF1"),
      "TestRocAuc"           : testReport.get("RocAuc"),
      "TestBrierScore"       : testReport.get("BrierScore"),
      "TestEce"              : testReport.get("ExpectedCalibrationError"),
      "ParameterCount"       : runReport.get("ParameterCount"),
      "CheckpointBytes"      : runReport.get("CheckpointBytes"),
      "TotalSeconds"         : resourceProfile.get("TotalSeconds"),
      "CpuEnergyJoules"      : resourceProfile.get("CpuEnergyJoules"),
      "GpuEnergyJoules"      : resourceProfile.get("GpuEnergyJoules"),
      "TotalEnergyJoules"    : resourceProfile.get("TotalEnergyJoules"),
      "Co2EstimateKg"        : resourceProfile.get("Co2EstimateKg"),
      "TestAccuracyBootstrap": accuracyBootstrap,
    })
  # Guard against an empty ranking.
  if (not rankingRecords):
    # Raise an actionable empty-ranking error.
    raise RuntimeError("Zoo ranking resolved no finished models inside '{}'.".format(zooFolder))
  # Sort the records by the selection metric in descending order.
  rankingRecords = sorted(rankingRecords, key=lambda record: (record[selectionMetric] or 0.0), reverse=True)
  # Resolve the top-K model names feeding the fusion study.
  topModelNames = [record["Model"] for record in rankingRecords[:max(topK, 0)]]
  # Log the resolved ranking.
  logger.info("Model-zoo ranking by {} (derived from the per-sample prediction probabilities):".format(selectionMetric))
  # Iterate over every ranked record.
  for (rankIndex, record) in enumerate(rankingRecords, start=1):
    # Emit one ranking line per model.
    logger.info(
      "  {:2d}. {:<24s} {} = {}, accuracy = {:.4f}, ROC-AUC = {}, params = {}, time = {}s, energy = {} J{}.".format(
        rankIndex, record["Model"], selectionMetric,
        "{:.4f}".format(record[selectionMetric]) if (record[selectionMetric] is not None) else "n/a",
        record["TestAccuracy"],
        "{:.4f}".format(record["TestRocAuc"]) if (record["TestRocAuc"] is not None) else "n/a",
        record["ParameterCount"],
        "{:.1f}".format(record["TotalSeconds"]) if (record["TotalSeconds"] is not None) else "n/a",
        "{:.0f}".format(record["TotalEnergyJoules"]) if (record["TotalEnergyJoules"] is not None) else "n/a",
        " [TOP-{}]".format(topK) if (record["Model"] in topModelNames) else ""))
  # Return the ranking records and the top-K names.
  return rankingRecords, topModelNames


def RunZooStatisticalComparisons(zooFolder, rankingRecords, config, logger):
  """
  Run the pairwise McNemar comparisons between every finished zoo model.

  Parameters:
    zooFolder (str): Root folder of the model-zoo study.
    rankingRecords (list[dict]): Ranking records with Model keys.
    config (dict): The complete parsed configuration dictionary.
    logger (logging.Logger): Logger for comparison diagnostics.

  Returns:
    list[dict]: One comparison record per unordered model pair.
  """
  # Resolve the ranked model names in ranking order.
  modelNames = [record["Model"] for record in rankingRecords]
  # Allocate the collected model names whose predictions loaded.
  collectedNames = []
  # Allocate the correctness vectors per model.
  correctnessVectors = []
  # Allocate the aligned probability matrices per model.
  probabilityMatrices = []
  # Resolve the shared true label vector from the first readable model.
  yTrue = None
  # Iterate over every ranked model.
  for modelName in modelNames:
    # Load the model's test predictions.
    predictionFrame = LoadSplitPredictions(zooFolder, modelName, "Test")
    # Skip the model when its predictions are absent.
    if (predictionFrame is None):
      # Log the skip loudly.
      logger.warning("Zoo comparison: no test predictions for '{}'; the pairwise tests skip it.".format(modelName))
      # Continue with the next model.
      continue
    # Resolve the probability columns of this model.
    probabilityColumns = [column for column in predictionFrame.columns if (column.startswith("Prob"))]
    # Collect the correctness vector of this model.
    correctnessVectors.append((predictionFrame["True"] == predictionFrame["Pred"]).astype(int).tolist())
    # Collect the probability matrix of this model.
    probabilityMatrices.append(predictionFrame[probabilityColumns].to_numpy(dtype=np.float64))
    # Collect the comparable model name.
    collectedNames.append(modelName)
    # Resolve the shared labels from the first collected model.
    yTrue = yTrue if (yTrue is not None) else predictionFrame["True"].to_numpy(dtype=np.int64)
  # Guard against fewer than two comparable models.
  if (len(correctnessVectors) < 2):
    # Log the absence of pairwise tests.
    logger.info("Zoo comparison: fewer than two comparable models; the pairwise tests are skipped.")
    # Return an empty comparison list.
    return []
  # Resolve the statistical configuration section.
  statisticsConfig = config.get("StatisticalValidation", {})
  # Resolve the light bootstrap count for the pairwise tests.
  pairwiseBootstrapSamples = int(statisticsConfig.get("PairwiseBootstrapSamples", 1000))
  # Build every unordered pairwise comparison record.
  comparisons = BuildPairwiseComparisons(
    collectedNames,
    correctnessVectors,
    yTrue=yTrue,
    probabilityMatrices=probabilityMatrices,
    confidenceLevel=float(statisticsConfig.get("ConfidenceLevel", 0.95)),
    numSamples=pairwiseBootstrapSamples,
    seed=ResolveStatisticsSeed(config),
  )
  # Log every pairwise comparison summary.
  for comparison in comparisons:
    # Emit the comparison lines.
    for line in FormatClassifierComparison(comparison):
      # Log one summary line.
      logger.info("Zoo comparison - {}".format(line))
  # Return the pairwise comparison records.
  return comparisons


def RunModelZooStudy(config, modelOverride=None, options=None):
  """
  Execute the complete model-zoo study for the configured dataset.

  Parameters:
    config (dict): The complete parsed configuration dictionary.
    modelOverride (list or None): CLI-provided model name list override.
    options (dict or None): Branch toggles with CamelCase keys
      ("ResourceMonitoring").

  Returns:
    dict: The complete model-zoo report dictionary.
  """
  # Resolve the branch options with safe defaults.
  options = options or {}
  # Resolve the model-zoo configuration section.
  zooConfig = config.get("ModelZoo", {})
  # Resolve the zoo model names from the override or the configuration.
  modelNames = ResolveZooModels(config, zooConfig, modelOverride)
  # Resolve the shared training protocol applied to every model.
  protocol = ResolveZooProtocol(config, zooConfig)
  # Resolve the zoo trial seed (defaulting to the first configured seed).
  zooSeed = int(zooConfig.get("Seed", None) or ResolveStatisticsSeed(config))
  # Resolve the ranking selection metric.
  selectionMetric = str(zooConfig.get("SelectionMetric", "TestMacroF1"))
  # Resolve the number of top models feeding the fusion study.
  topK = int(zooConfig.get("TopK", 3))
  # Resolve the results root for the study folder.
  resultsRoot = ResolveStudyResultsRoot(config)
  # Create the single timestamped zoo study folder with its Aggregated subfolder.
  zooFolder = MakeStudyFolder("ViT-ModelZoo", resultsRoot=resultsRoot)
  # Configure the dual console-file logger once for the whole study.
  logger = SetupLogging(zooFolder)
  # Log the zoo study header.
  logger.info(
    "=== Model-zoo study: {} model(s) {} | seed {} | protocol optimizer {} / loss {} / {} epochs | selection metric {} | top {} for fusion ===".format(
      len(modelNames), modelNames, zooSeed, protocol["OptimizerName"], protocol["LossFunction"],
      protocol["NumEpochs"], selectionMetric, topK))
  # Log the dataset root for provenance.
  logger.info("Dataset root: {}".format(config.get("DataDir", "./data")))
  # Allocate the per-model run reports.
  runReports = []
  # Iterate over every configured zoo model sequentially.
  for (modelIndex, modelName) in enumerate(modelNames, start=1):
    # Log the individual model experiment startup.
    logger.info("Zoo model {}/{}: running '{}' as its own individual experiment (no baseline role).".format(
      modelIndex, len(modelNames), modelName))
    # Resolve the model's dedicated experiment folder.
    modelFolder = os.path.join(zooFolder, modelName)
    # Create the model experiment folder.
    os.makedirs(modelFolder, exist_ok=True)
    # Resolve the individual experiment start time.
    modelStart = time.time()
    # Execute one complete individual experiment for this model.
    try:
      # Run the individual experiment inside the study folder.
      runReport = RunIndividualModelExperiment(config, protocol, modelName, modelFolder, zooSeed, logger, options)
      # Collect the per-model run report.
      runReports.append(runReport)
    except Exception as exception:
      # Log the failed experiment loudly with the reason.
      logger.error("Individual experiment '{}' failed after {:.1f}s: {}. Continuing with the next model.".format(
        modelName, time.time() - modelStart, exception))
      # Import the traceback module for the detailed log record.
      import traceback

      # Write the full traceback into the study log for diagnosis.
      logger.debug(traceback.format_exc())
      # Continue with the next zoo model.
      continue
  # Guard against a study with no finished model.
  if (not runReports):
    # Raise an actionable empty-study error.
    raise RuntimeError("No individual model experiment finished inside '{}'. Inspect execution.log.".format(zooFolder))
  # Resolve the Aggregated subfolder of the zoo folder.
  aggregatedFolder = os.path.join(zooFolder, "Aggregated")
  # Resolve the statistical configuration section.
  statisticsConfig = config.get("StatisticalValidation", {})
  # Resolve the ranking bootstrap resample count.
  rankingBootstrapSamples = int(statisticsConfig.get("BootstrapSamples", 10000))
  # Build the ranking records and the top-K selection.
  (rankingRecords, topModelNames) = BuildZooRanking(
    zooFolder, modelNames, selectionMetric, topK, logger,
    bootstrapSamples=rankingBootstrapSamples, seed=ResolveStatisticsSeed(config))
  # Persist the ranking CSV into the Aggregated folder.
  rankingFrame = pd.DataFrame(rankingRecords)
  # Write the ranking frame to disk.
  rankingFrame.to_csv(os.path.join(aggregatedFolder, "ModelZooRanking.csv"), index=False)
  # Persist the top-model selection for the fusion study.
  DumpJsonFile(os.path.join(aggregatedFolder, "TopModels.json"), {
    "SelectionMetric": selectionMetric,
    "TopK"           : topK,
    "TopModels"      : topModelNames,
  })
  # Run the pairwise statistical comparisons between every zoo model.
  comparisons = RunZooStatisticalComparisons(zooFolder, rankingRecords, config, logger)
  # Persist the pairwise comparison report JSON.
  DumpJsonFile(os.path.join(aggregatedFolder, "ModelZooComparisons.json"), comparisons)
  # Resolve the visualization configuration section.
  visualizationConfig = config.get("Visualization", {})
  # Resolve the configured figure resolution.
  visualizationDpi = int(visualizationConfig.get("Dpi", 720))
  # Resolve the configured figure file extension.
  visualizationFormat = str(visualizationConfig.get("Format", "png"))
  # Plot the zoo ranking chart with the top-K highlight.
  PlotModelRanking(
    rankingRecords, aggregatedFolder, fileName="ModelZooRanking.{}".format(visualizationFormat),
    dpi=visualizationDpi, selectionMetric=selectionMetric, topK=topK)
  # Plot the grouped per-metric model comparison.
  PlotModelComparisonMatrix(
    rankingRecords, aggregatedFolder, fileName="ModelComparisonMatrix.{}".format(visualizationFormat),
    dpi=visualizationDpi)
  # Plot the resource comparison across the finished models.
  resourceRecords = [record for record in rankingRecords if (record.get("TotalSeconds") is not None)]
  # Plot only when at least one resource profile exists.
  if (resourceRecords):
    # Map the ranking records into the monitor-record shape of the figure.
    monitorShapedRecords = [{
      "Label"          : record["Model"],
      "TotalSeconds"   : record.get("TotalSeconds") or 0.0,
      "CpuEnergyJoules": record.get("CpuEnergyJoules") or 0.0,
      "GpuEnergyJoules": record.get("GpuEnergyJoules") or 0.0,
    } for record in resourceRecords]
    # Render the time-and-energy comparison figure.
    PlotResourceProfile(
      monitorShapedRecords, aggregatedFolder, fileName="ResourceProfileComparison.{}".format(visualizationFormat),
      dpi=visualizationDpi)
  # Assemble the complete zoo report dictionary.
  report = {
    "ZooFolder"      : zooFolder,
    "Models"         : modelNames,
    "Seed"           : zooSeed,
    "SelectionMetric": selectionMetric,
    "TopK"           : topK,
    "Ranking"        : rankingRecords,
    "TopModels"      : topModelNames,
    "Comparisons"    : comparisons,
    "RunReports"     : runReports,
  }
  # Persist the complete zoo report JSON.
  DumpJsonFile(os.path.join(aggregatedFolder, "ModelZooReport.json"), report)
  # Persist the statistical report JSON for the export convention.
  ExportStatisticalReport({"Ranking": rankingRecords, "Comparisons": comparisons}, aggregatedFolder,
                          fileName="ModelZooStatistics.json")
  # Write the zoo-level metadata snapshot.
  WriteRunMetadata(zooFolder, {
    "Study"          : "ModelZoo",
    "Dataset"        : os.path.basename(os.path.normpath(str(config.get("DataDir", "./data")))),
    "Models"         : modelNames,
    "Seed"           : zooSeed,
    "SelectionMetric": selectionMetric,
    "TopK"           : topK,
    "TopModels"      : topModelNames,
  })
  # Log the study completion with the top-K selection.
  logger.info("Model-zoo study complete: {} model(s) ranked in '{}'; top {} for fusion: {}.".format(
    len(rankingRecords), zooFolder, topK, topModelNames))
  # Return the complete zoo report dictionary.
  return report


# ==============================================================================
# ALTPHASE 1 EXECUTION ENTRY POINT.
# ==============================================================================


if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the model-zoo individual experiments phase.")
  # Ignore warnings and update the matplotlib settings for headless rendering.
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Check if CUDA is available and set the device accordingly.
  if (torch.cuda.is_available()):
    # Set the device to CUDA.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Print the device being used.
    fprint(f"Using device: {device}")
    # Calculate and print the GPU memory.
    gpuMemory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0
    # Print the GPU memory value.
    fprint(f"GPU Memory: {gpuMemory:.2f} GB")
  else:
    # Set the device to CPU if CUDA is not available.
    device = torch.device("cpu")
    # Print the device being used.
    fprint(f"Using device: {device}")

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(
    description="AltPhase1 - Model-Zoo Individual Experiments: every configured architecture runs as "
                "its own complete individual experiment under the identical shared protocol (no baseline roles), "
                "followed by the probability-derived ranking, the top-K selection, and the pairwise McNemar "
                "significance tests. Every setting is read from config.pytorch.yaml exactly like the other phases.")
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

  # Assemble the branch toggles for the study from the configuration only.
  options = {
    "ResourceMonitoring": bool(config.get("ResourceMonitoring", {}).get("Enabled", True)),
  }

  # Print the study banner.
  fprint("=" * 60)
  # Print the study title.
  fprint("Model-Zoo Individual Experiments (top-K selection)")
  # Print the configuration path.
  fprint(f"Config: {Path(args.config)}")
  # Print the study banner separator.
  fprint("=" * 60)

  # Execute the complete model-zoo study with every setting from the configuration.
  report = RunModelZooStudy(config, modelOverride=None, options=options)

  # Print the final summary for the user.
  fprint("=" * 60)
  # Print the ranking summary.
  fprint("Top models for the fusion study: {}".format(", ".join(report["TopModels"])))
  # Print the zoo folder for the fusion step.
  fprint("Run the fusion study next: python AltPhase2_TopKFusionStudy.py (the zoo folder '{}' is resolved "
         "automatically from the Fusion.ZooFolder key of config.pytorch.yaml).".format(report["ZooFolder"]))
  # Print the completion line.
  fprint("Model-zoo study complete.")
