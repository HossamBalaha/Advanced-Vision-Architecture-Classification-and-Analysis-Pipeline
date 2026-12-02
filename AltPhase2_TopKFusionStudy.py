# ==============================================================================
# ALTERNATIVE PHASE 2 - TOP-K FUSION STUDY (PREDICTION-PROBABILITY FUSION).
# ==============================================================================
# An alternative-approach study standing outside the numbered analysis sequence
# (Phase1 to Phase11): fuses the top-K model-zoo members' prediction
# probabilities (resolved from the finished AltPhase1 study folder) with the six
# configured mechanisms: SoftVoting
# (grid-searched weighted arithmetic mean), HardVoting (majority vote with
# summed-probability tie-breaks), GeometricMean (mean of log-probabilities),
# RankBorda (Borda count over per-member class rankings), Stacking
# (multinomial logistic-regression meta-learner), and SEAttention (the learned
# Squeeze-and-Excitation attention gate). Every mechanism fits on the members'
# Val prediction probabilities and is evaluated on the held-out Test prediction
# probabilities, each with the full interpretation bundle of the main pipeline
# plus the probability-level extras, the learned parameters, the fit trajectory,
# its own resource profile, the aggregated comparison, and the McNemar
# significance tests against the best individual member. The mechanisms and the
# study engine are defined inside this file; the shared helpers (the study
# folders, the logging, the interpretation exporter, the statistical machinery,
# the resource monitor, and the probability-level figures) are imported from
# AltPhase1, and every setting is read from config.pytorch.yaml exactly like the
# other phases: the command line carries only the optional --config path, while
# the zoo folder (Fusion.ZooFolder, with the automatic discovery of the newest
# ViT-ModelZoo_<Timestamp> study folder), the members, the mechanisms, and the
# resource-monitoring toggle come from the Fusion and ResourceMonitoring
# sections.

# Import the argparse module for command-line interface.
import argparse
# Import the logging module for fusion-mechanism diagnostics.
import logging
# Import the operating system module for filesystem operations.
import os
# Import the pathlib module for filesystem paths.
from pathlib import Path

# Import NumPy for numerical array operations.
import numpy as np
# Import the pandas library for comparison and prediction tables.
import pandas as pd
# Import PyTorch for the SE attention gate training.
import torch
# Import the torch neural-network module for the gate definition.
import torch.nn as nn
# Import the torch functional module for the gate loss.
import torch.nn.functional as F
# Import the HMB initializations used by the pipeline phases.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the HMB console printer and configuration reader.
from HMB.Utils import fprint, ReadProjectConfig
# Import the scikit-learn metric helpers used during mechanism fitting.
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Import the shared study helpers of the model-zoo alternative phase.
from AltPhase1_ModelZooIndividualExperiments import (
  BootstrapConfidenceInterval,
  CompareClassifiers,
  DumpJsonFile,
  FormatClassifierComparison,
  LoadPickleFile,
  MakeStudyFolder,
  PlotAgreementMatrix,
  PlotFitCurve,
  PlotFusionComparison,
  PlotFusionWeights,
  PlotResourceProfile,
  PlotSEGateHeatmap,
  ReadJsonFile,
  ResolveStatisticsSeed,
  ResolveStudyResultsRoot,
  ResourceMonitor,
  SavePickleFile,
  SetupLogging,
  WriteRunMetadata,
  WriteSplitInterpretation,
)

# ==============================================================================
# PROBABILITY-LEVEL FUSION MECHANISMS FOR THE TOP-K MODEL-ZOO MEMBERS.
# ==============================================================================


# Resolve the shared module logger for fusion diagnostics.
moduleLogger = logging.getLogger(__name__)


class FusionMechanism:
  """
  Base class defining the shared fusion-mechanism contract.

  Subclasses implement the fitting and prediction logic; the base class
  only holds the resolved configuration, logger, member names, and class
  count so every mechanism reports them uniformly.
  """

  # Declare the human-readable mechanism name overridden by subclasses.
  Name = "FusionMechanism"

  def __init__(self, fusionConfig=None, memberNames=None, numClasses=4, logger=None):
    """
    Initialize the shared mechanism state.

    Parameters:
      fusionConfig (dict or None): Fusion section from config.pytorch.yaml.
      memberNames (list or None): Ordered display names of the fused members.
      numClasses (int): Number of classes K.
      logger (logging.Logger or None): Logger for fitting diagnostics.
    """
    # Resolve the configuration fallback.
    self.fusionConfig = fusionConfig or {}
    # Persist the ordered member display names.
    self.memberNames = list(memberNames or [])
    # Persist the number of fused classes.
    self.numClasses = int(numClasses)
    # Persist the number of fused members.
    self.numMembers = len(self.memberNames)
    # Resolve the shared logger fallback.
    self.logger = logger or moduleLogger
    # Initialize the fit history record list.
    self.fitHistory = []

  def Fit(self, probabilityStack, labels):
    """
    Fit the mechanism on the validation probability stack.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Raise the base-class contract error.
    raise NotImplementedError("FusionMechanism subclasses must implement Fit.")

  def Predict(self, probabilityStack):
    """
    Fuse one probability stack into fused probabilities and predictions.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), fusedPredictions or None).
    """
    # Raise the base-class contract error.
    raise NotImplementedError("FusionMechanism subclasses must implement Predict.")

  def GetParameters(self):
    """
    Expose the learned fusion parameters for reporting and figures.

    Returns:
      dict: Mechanism-specific CamelCase parameter dictionary.
    """
    # Return an empty parameter dictionary by default.
    return {}

  def _ValidateStack(self, probabilityStack):
    """
    Validate a member-major probability stack and return its shape.

    Parameters:
      probabilityStack (array-like): (M, N, K) probability stack.

    Returns:
      tuple: (stack ndarray, sampleCount, memberCount, classCount).
    """
    # Convert the stack to a floating-point NumPy array.
    stack = np.asarray(probabilityStack, dtype=np.float64)
    # Guard against non-three-dimensional stacks.
    if (stack.ndim != 3):
      # Raise a descriptive shape error.
      raise ValueError("Expected a (M, N, K) probability stack; received shape {}.".format(stack.shape))
    # Unpack the member, sample, and class dimensions.
    (memberCount, sampleCount, classCount) = stack.shape
    # Validate the member count against the configured members.
    if (memberCount != self.numMembers):
      # Raise a descriptive member-count error.
      raise ValueError(
        "Probability stack carries {} members but {} members are configured.".format(memberCount, self.numMembers))
    # Validate the class count against the configured classes.
    if (classCount != self.numClasses):
      # Raise a descriptive class-count error.
      raise ValueError(
        "Probability stack carries {} classes but {} classes are configured.".format(classCount, self.numClasses))
    # Return the validated stack and its dimensions.
    return stack, sampleCount, memberCount, classCount


class SoftVotingFusion(FusionMechanism):
  """
  Weighted arithmetic-mean fusion with validation-optimized member weights.

  The member weights live on the probability simplex and are resolved by a
  deterministic grid search that maximizes the validation Macro-F1 with the
  validation accuracy as the first tie-breaker and the proximity to the
  uniform weighting as the second tie-breaker.
  """

  # Declare the human-readable mechanism name.
  Name = "SoftVoting"

  def Fit(self, probabilityStack, labels):
    """
    Grid-search the simplex weights that maximize validation Macro-F1.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Resolve the grid step of the simplex search.
    gridStep = float(self.fusionConfig.get("WeightGridStep", 0.05))
    # Guard against degenerate grid steps.
    if ((gridStep <= 0.0) or (gridStep > 1.0)):
      # Fall back to the default step for invalid configurations.
      gridStep = 0.05
    # Resolve the integer number of weight grid levels per member.
    levelCount = int(round(1.0 / gridStep))
    # Enumerate every integer weight composition summing to levelCount.
    compositions = self._EnumerateCompositions(memberCount, levelCount)
    # Allocate the best tracker values.
    bestScore = (-float("inf"), -float("inf"), float("inf"))
    # Initialize the best weight vector.
    bestWeights = np.full(memberCount, 1.0 / memberCount)
    # Iterate over every candidate simplex composition.
    for composition in compositions:
      # Convert the integer composition into normalized weights.
      weights = np.asarray(composition, dtype=np.float64) / levelCount
      # Compute the weighted arithmetic mean of the member probabilities.
      fused = np.tensordot(weights, stack, axes=1)
      # Resolve the fused class predictions.
      predictions = fused.argmax(axis=1)
      # Compute the validation Macro-F1 of the composition.
      macroF1 = float(f1_score(labels, predictions, average="macro", zero_division=0))
      # Compute the validation accuracy of the composition.
      accuracy = float(accuracy_score(labels, predictions))
      # Resolve the uniformity deviation as the second tie-breaker.
      deviation = float(np.max(np.abs(weights - (1.0 / memberCount))))
      # Assemble the sortable score tuple.
      score = (macroF1, accuracy, -deviation)
      # Keep the composition when it strictly improves the score.
      if (score > bestScore):
        # Store the improved score tuple.
        bestScore = score
        # Store the improved weight vector.
        bestWeights = weights
    # Persist the resolved simplex weights.
    self.weights = bestWeights
    # Record the single fit-history entry of the grid search.
    self.fitHistory.append({
      "Iteration": 1,
      "MacroF1"  : bestScore[0],
      "Accuracy" : bestScore[1],
    })
    # Log the resolved weights and the search size.
    self.logger.info(
      "SoftVotingFusion: selected weights {} over {} simplex candidates (validation Macro-F1 = {:.4f}).".format(
        [round(value, 4) for value in self.weights], len(compositions), bestScore[0]))

  def _EnumerateCompositions(self, memberCount, levelCount):
    """
    Enumerate every integer composition of levelCount into memberCount parts.

    Parameters:
      memberCount (int): Number of members receiving weight mass.
      levelCount (int): Total integer mass of one composition.

    Returns:
      list[tuple]: Every integer composition summing to levelCount.
    """
    # Return the single trivial composition for one member.
    if (memberCount == 1):
      # Yield the full mass to the single member.
      return [(levelCount,)]
    # Allocate the composition collector.
    compositions = []
    # Iterate the first member's mass over every feasible level.
    for firstMass in range(levelCount, -1, -1):
      # Recursively enumerate the remaining members' masses.
      for remainder in self._EnumerateCompositions(memberCount - 1, levelCount - firstMass):
        # Prepend the first member's mass to the remainder composition.
        compositions.append((firstMass,) + remainder)
    # Return every enumerated composition.
    return compositions

  def Predict(self, probabilityStack):
    """
    Fuse the stack with the resolved simplex weights.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), None).
    """
    # Validate the stack and resolve its dimensions.
    stack, _, memberCount, _ = self._ValidateStack(probabilityStack)
    # Fuse the member probabilities with the learned weights.
    fused = np.tensordot(self.weights, stack, axes=1)
    # Renormalize the fused rows to guard against rounding drift.
    fused = fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities without a prediction override.
    return fused, None

  def GetParameters(self):
    """
    Expose the resolved member weights.

    Returns:
      dict: Member-name to weight mapping.
    """
    # Map every member name to its resolved weight.
    return {"Weights": {name: float(weight) for (name, weight) in zip(self.memberNames, self.weights)}}


class HardVotingFusion(FusionMechanism):
  """
  Majority-vote fusion over the member class predictions.

  Every member votes for its argmax class; the fused prediction is the
  majority class, with ties broken by the highest summed member
  probability. The reported probability matrix is the member-mean
  probability row rescaled so the majority class carries the vote share,
  keeping the downstream ROC and calibration diagnostics well-defined.
  """

  # Declare the human-readable mechanism name.
  Name = "HardVoting"

  def Fit(self, probabilityStack, labels):
    """
    Record the member agreement statistics (no parameter fitting needed).

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Resolve the per-member validation predictions.
    memberPredictions = stack.argmax(axis=2)
    # Resolve the majority-vote validation predictions.
    fused, _ = self.Predict(probabilityStack)
    # Compute the fraction of samples where every member agrees.
    unanimous = float(np.mean(np.all(memberPredictions == memberPredictions[0:1], axis=0)))
    # Record the agreement statistics into the fit history.
    self.fitHistory.append({
      "Iteration"    : 1,
      "UnanimousRate": unanimous,
      "MacroF1"      : float(f1_score(labels, fused.argmax(axis=1), average="macro", zero_division=0)),
      "Accuracy"     : float(accuracy_score(labels, fused.argmax(axis=1))),
    })
    # Log the unanimous agreement rate.
    self.logger.info("HardVotingFusion: unanimous member agreement on {:.2%} of validation samples.".format(unanimous))

  def Predict(self, probabilityStack):
    """
    Fuse the stack through per-sample majority voting.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), fusedPredictions (N,)).
    """
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Allocate the one-hot vote counter.
    votes = np.zeros((sampleCount, classCount), dtype=np.float64)
    # Count every member's argmax vote.
    for memberIndex in range(memberCount):
      # Resolve this member's predicted class per sample.
      memberPredictions = stack[memberIndex].argmax(axis=1)
      # Add one vote per sample into the counter.
      votes[np.arange(sampleCount), memberPredictions] += 1.0
    # Resolve the summed member probabilities for the tie-breaker.
    meanProbabilities = stack.mean(axis=0)
    # Break vote ties by the highest summed member probability.
    voteScores = votes + (meanProbabilities * 0.5)
    # Resolve the fused majority predictions.
    fusedPredictions = voteScores.argmax(axis=1)
    # Build the fused probability matrix: vote share blended with the mean.
    fused = (votes / memberCount) * 0.5 + meanProbabilities * 0.5
    # Force the majority class probability to dominate the row.
    fused[np.arange(sampleCount), fusedPredictions] = np.maximum(
      fused[np.arange(sampleCount), fusedPredictions], (1.0 - 1e-6))
    # Renormalize the fused rows to a proper simplex.
    fused = fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities and the majority predictions.
    return fused, fusedPredictions

  def GetParameters(self):
    """
    Report the tie-breaking rule of the vote.

    Returns:
      dict: Static mechanism parameter summary.
    """
    # Return the tie-breaker documentation.
    return {"TieBreaker": "highest summed member probability"}


class GeometricMeanFusion(FusionMechanism):
  """
  Geometric-mean fusion computed in the log-probability space.

  The fused probability is proportional to the exponential of the mean of
  the member log-probabilities, which sharpens consensus and dampens
  outlier members that assign near-zero probability to a consensus class.
  """

  # Declare the human-readable mechanism name.
  Name = "GeometricMean"

  def Fit(self, probabilityStack, labels):
    """
    Record the uniform-weight validation statistics (no fitting needed).

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Fuse the validation stack once for the summary statistics.
    fused, _ = self.Predict(probabilityStack)
    # Record the uniform geometric-mean validation performance.
    self.fitHistory.append({
      "Iteration": 1,
      "MacroF1"  : float(f1_score(labels, fused.argmax(axis=1), average="macro", zero_division=0)),
      "Accuracy" : float(accuracy_score(labels, fused.argmax(axis=1))),
    })
    # Log the completed no-op fit.
    self.logger.info("GeometricMeanFusion: uniform log-space fusion configured (validation Macro-F1 = {:.4f}).".format(
      self.fitHistory[0]["MacroF1"]))

  def Predict(self, probabilityStack):
    """
    Fuse the stack through the mean of the log-probabilities.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), None).
    """
    # Validate the stack and resolve its dimensions.
    stack, _, memberCount, _ = self._ValidateStack(probabilityStack)
    # Clamp the probabilities away from zero for the logarithm.
    clamped = np.clip(stack, 1e-12, 1.0)
    # Average the log-probabilities over the members.
    logMean = np.log(clamped).mean(axis=0)
    # Exponentiate back into the probability domain.
    fused = np.exp(logMean - logMean.max(axis=1, keepdims=True))
    # Renormalize the fused rows to a proper simplex.
    fused = fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities without a prediction override.
    return fused, None

  def GetParameters(self):
    """
    Report the uniform weighting of the geometric mean.

    Returns:
      dict: Member-name to weight mapping.
    """
    # Return the uniform weight per member.
    uniformWeight = 1.0 / max(self.numMembers, 1)
    # Map every member name to the uniform weight.
    return {"Weights": {name: uniformWeight for name in self.memberNames}}


class RankBordaFusion(FusionMechanism):
  """
  Borda-count rank fusion over the member class rankings.

  Every member ranks the K classes by probability; class c collects
  (K - rank) Borda points per member. The normalized point totals form the
  fused probability matrix, which keeps the mechanism robust to member
  calibration differences because only the ordinal information is fused.
  """

  # Declare the human-readable mechanism name.
  Name = "RankBorda"

  def Fit(self, probabilityStack, labels):
    """
    Record the rank-fusion validation statistics (no fitting needed).

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Fuse the validation stack once for the summary statistics.
    fused, _ = self.Predict(probabilityStack)
    # Record the Borda validation performance.
    self.fitHistory.append({
      "Iteration": 1,
      "MacroF1"  : float(f1_score(labels, fused.argmax(axis=1), average="macro", zero_division=0)),
      "Accuracy" : float(accuracy_score(labels, fused.argmax(axis=1))),
    })
    # Log the completed no-op fit.
    self.logger.info("RankBordaFusion: Borda rank fusion configured (validation Macro-F1 = {:.4f}).".format(
      self.fitHistory[0]["MacroF1"]))

  def Predict(self, probabilityStack):
    """
    Fuse the stack through per-member Borda point totals.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), None).
    """
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Allocate the Borda point accumulator.
    points = np.zeros((sampleCount, classCount), dtype=np.float64)
    # Iterate over every member.
    for memberIndex in range(memberCount):
      # Resolve the descending rank of every class per sample.
      order = np.argsort(-stack[memberIndex], axis=1, kind="stable")
      # Allocate the rank position matrix.
      ranks = np.empty_like(order)
      # Scatter the rank positions into the rank matrix.
      ranks[np.arange(sampleCount)[:, None], order] = np.arange(classCount)[None, :]
      # Add the Borda points of this member (highest rank earns K points).
      points += (classCount - ranks)
    # Normalize the point totals into a probability simplex.
    fused = points / np.maximum(points.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities without a prediction override.
    return fused, None

  def GetParameters(self):
    """
    Report the Borda point scheme.

    Returns:
      dict: Static mechanism parameter summary.
    """
    # Return the scoring rule documentation.
    return {"Scoring": "class c earns (K - rank) points per member"}


class StackingFusion(FusionMechanism):
  """
  Logistic-regression stacking over the concatenated member probabilities.

  A multinomial logistic regression is fit on the (N, M*K) concatenated
  validation probabilities and predicts the fused probabilities. The
  meta-learner can re-weight members per class and per sample, which the
  fixed-weight mechanisms cannot express.
  """

  # Declare the human-readable mechanism name.
  Name = "Stacking"

  def Fit(self, probabilityStack, labels):
    """
    Fit the multinomial logistic-regression meta-learner on validation.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Import the scikit-learn estimator lazily.
    from sklearn.linear_model import LogisticRegression

    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Build the concatenated validation feature matrix.
    features = stack.transpose(1, 0, 2).reshape(sampleCount, memberCount * classCount)
    # Resolve the meta-learner hyperparameters from the configuration.
    maxIter = int(self.fusionConfig.get("Stacking", {}).get("MaxIter", 1000))
    # Resolve the regularization inverse strength.
    cValue = float(self.fusionConfig.get("Stacking", {}).get("C", 1.0))
    # Resolve the solver name from the configuration.
    solverName = str(self.fusionConfig.get("Stacking", {}).get("Solver", "lbfgs")).lower()
    # Guard against deprecated solver names.
    if (solverName not in ("lbfgs", "saga", "newton-cg")):
      # Fall back to the default modern solver.
      solverName = "lbfgs"
    # Instantiate the multinomial logistic-regression meta-learner.
    self.metaLearner = LogisticRegression(max_iter=maxIter, C=cValue, solver=solverName)
    # Fit the meta-learner on the validation features and labels.
    self.metaLearner.fit(features, np.asarray(labels, dtype=np.int64))
    # Record the fit convergence summary.
    self.fitHistory.append({
      "Iteration"     : 1,
      "MacroF1"       : float(f1_score(labels, self.metaLearner.predict(features), average="macro", zero_division=0)),
      "Accuracy"      : float(accuracy_score(labels, self.metaLearner.predict(features))),
      "Solver"        : solverName,
      "Regularization": cValue,
    })
    # Log the fitted meta-learner summary.
    self.logger.info(
      "StackingFusion: logistic-regression meta-learner fit on {} validation samples (solver = {}, C = {}, classes = {}).".format(
        sampleCount, solverName, cValue, list(self.metaLearner.classes_)))

  def Predict(self, probabilityStack):
    """
    Fuse the stack through the fitted meta-learner.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), None).
    """
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Build the concatenated prediction feature matrix.
    features = stack.transpose(1, 0, 2).reshape(sampleCount, memberCount * classCount)
    # Guard against an unfitted meta-learner.
    if (not hasattr(self, "metaLearner")):
      # Raise a descriptive unfitted-state error.
      raise RuntimeError("StackingFusion.Predict was called before Fit.")
    # Predict the fused probabilities through the meta-learner.
    fused = self.metaLearner.predict_proba(features)
    # Return the fused probabilities without a prediction override.
    return fused, None

  def GetParameters(self):
    """
    Expose the meta-learner intercepts and per-class coefficients.

    Returns:
      dict: Intercept and coefficient summaries keyed by class.
    """
    # Guard against an unfitted meta-learner.
    if (not hasattr(self, "metaLearner")):
      # Return an empty parameter dictionary.
      return {}
    # Resolve the coefficient block size (the class count).
    classCount = self.numClasses
    # Allocate the per-class coefficient summary.
    coefficients = {}
    # Iterate over every fitted class row.
    for (classIndex, className) in enumerate(self.metaLearner.classes_):
      # Slice this class's coefficient block per member.
      memberBlocks = {
        memberName: [round(float(value), 6) for value in
                     self.metaLearner.coef_[classIndex][(memberIndex * classCount):((memberIndex + 1) * classCount)]]
        for (memberIndex, memberName) in enumerate(self.memberNames)}
      # Store the class's intercept and member blocks.
      coefficients[str(className)] = {
        "Intercept": round(float(self.metaLearner.intercept_[classIndex]), 6),
        "Members"  : memberBlocks,
      }
    # Return the coefficient summary dictionary.
    return {"Coefficients": coefficients}


class SEAttentionGate(nn.Module):
  """
  Squeeze-and-Excitation attention gate over the fused probability vector.

  The concatenated member probabilities (M x K channels) form the channel
  descriptor, exactly the squeezed representation a classical SE block
  consumes. The excitation path is a bottleneck multilayer perceptron with
  a sigmoid output that produces one gate per member and class channel; the
  gated channels are summed over the members and renormalized into the
  fused class probabilities.
  """

  def __init__(self, numMembers, numClasses, reduction=4):
    """
    Initialize the excitation bottleneck over the M x K channels.

    Parameters:
      numMembers (int): Number of fused members M.
      numClasses (int): Number of fused classes K.
      reduction (int): Bottleneck reduction ratio r.
    """
    # Initialize the parent module.
    super().__init__()
    # Persist the member count for the forward reshape.
    self.numMembers = numMembers
    # Persist the class count for the forward reshape.
    self.numClasses = numClasses
    # Resolve the total channel count of the descriptor.
    channelCount = numMembers * numClasses
    # Resolve the bottleneck width with a minimum of one unit.
    hiddenUnits = max(channelCount // max(reduction, 1), 1)
    # Create the squeeze-and-excitation bottleneck gating multilayer perceptron.
    self.excitation = nn.Sequential(
      nn.Linear(channelCount, hiddenUnits),
      nn.ReLU(inplace=True),
      nn.Linear(hiddenUnits, channelCount),
      nn.Sigmoid(),
    )

  def forward(self, descriptor):
    """
    Gate the member channels and aggregate them into fused probabilities.

    Parameters:
      descriptor (torch.Tensor): (N, M x K) concatenated member probabilities.

    Returns:
      torch.Tensor: (N, K) fused class probabilities.
    """
    # Resolve the batch size of the descriptor.
    batchSize = descriptor.shape[0]
    # Compute the sigmoid channel gates through the excitation path.
    gates = self.excitation(descriptor)
    # Re-scale every member-class channel by its gate.
    gated = descriptor * gates
    # Aggregate the gated channels over the members.
    aggregated = gated.view(batchSize, self.numMembers, self.numClasses).sum(dim=1)
    # Renormalize the aggregated rows into valid probabilities.
    return aggregated / aggregated.sum(dim=1, keepdim=True).clamp(min=1e-12)


class SEAttentionFusion(FusionMechanism):
  """
  Learned Squeeze-and-Excitation attention fusion of the member probabilities.

  The mechanism trains one SEAttentionGate on the validation probability
  stack with the negative log-likelihood of the fused probabilities. The
  learned gates re-scale every member's class probabilities before the
  weighted aggregation, so the fusion itself attends over members and
  classes instead of using fixed weights.
  """

  # Declare the human-readable mechanism name.
  Name = "SEAttention"

  def Fit(self, probabilityStack, labels):
    """
    Train the SE attention gate on the validation probability stack.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.
      labels (numpy.ndarray): (N,) integer validation labels.

    Returns:
      None
    """
    # Import the seed helper used by the main pipeline.
    from HMB.Initializations import SeedEverything

    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Resolve the SE-attention configuration subsection.
    seConfig = self.fusionConfig.get("SEAttention", {})
    # Resolve the bottleneck reduction ratio.
    reduction = int(seConfig.get("HiddenReduction", 4))
    # Resolve the training epochs of the gate.
    epochs = int(seConfig.get("Epochs", 200))
    # Resolve the gate learning rate.
    learningRate = float(seConfig.get("LearningRate", 0.01))
    # Resolve the gate weight decay.
    weightDecay = float(seConfig.get("WeightDecay", 1e-4))
    # Resolve the gate batch size.
    batchSize = int(seConfig.get("BatchSize", 256))
    # Resolve the deterministic training seed.
    seed = int(seConfig.get("Seed", 123))
    # Seed every generator for the deterministic gate fit.
    SeedEverything(seed)
    # Cache the raw validation stack for the post-fit gate reporting.
    self.validationStack = np.asarray(probabilityStack, dtype=np.float64)
    # Build the concatenated validation feature matrix.
    features = stack.transpose(1, 0, 2).reshape(sampleCount, memberCount * classCount)
    # Convert the features and labels into float32 tensors.
    featureTensor = torch.from_numpy(features).to(torch.float32)
    # Convert the labels into an integer tensor.
    labelTensor = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    # Instantiate the SE attention gate.
    self.gate = SEAttentionGate(memberCount, classCount, reduction=reduction)
    # Build the gate optimizer with the configured settings.
    optimizer = torch.optim.AdamW(self.gate.parameters(), lr=learningRate, weight_decay=weightDecay)
    # Log the gate training startup.
    self.logger.info(
      "SEAttentionFusion: training the SE gate on {} validation samples (reduction = {}, epochs = {}, lr = {}, batch = {}, seed = {}).".format(
        sampleCount, reduction, epochs, learningRate, batchSize, seed))
    # Reset the fit history before the deterministic epoch loop.
    self.fitHistory = []
    # Iterate over the gate training epochs.
    for epoch in range(epochs):
      # Resolve the deterministic epoch permutation.
      permutation = torch.randperm(sampleCount)
      # Initialize the epoch loss accumulator.
      lossSum = 0.0
      # Initialize the epoch sample counter.
      sampleCounter = 0
      # Iterate over the shuffled minibatches.
      for startIndex in range(0, sampleCount, batchSize):
        # Slice the current batch indices.
        batchIndices = permutation[startIndex:(startIndex + batchSize)]
        # Slice the batch features and labels.
        batchFeatures = featureTensor[batchIndices]
        # Slice the batch labels.
        batchLabels = labelTensor[batchIndices]
        # Compute the fused batch probabilities.
        fused = self.gate(batchFeatures)
        # Compute the negative log-likelihood of the true classes.
        loss = F.nll_loss(torch.log(fused.clamp(min=1e-12)), batchLabels)
        # Reset the accumulated gradients.
        optimizer.zero_grad(set_to_none=True)
        # Backpropagate the batch loss.
        loss.backward()
        # Perform one optimizer step.
        optimizer.step()
        # Accumulate the batch-weighted loss.
        lossSum += float(loss.item()) * len(batchIndices)
        # Accumulate the consumed sample count.
        sampleCounter += len(batchIndices)
      # Fuse the full validation set once per epoch for the metrics.
      with torch.inference_mode():
        # Resolve the epoch's fused validation probabilities.
        fusedValidation = self.gate(featureTensor).cpu().numpy()
      # Resolve the epoch's validation predictions.
      predictions = fusedValidation.argmax(axis=1)
      # Assemble the epoch fit history record.
      record = {
        "Epoch"   : epoch + 1,
        "Loss"    : lossSum / max(sampleCounter, 1),
        "Accuracy": float(accuracy_score(labels, predictions)),
        "MacroF1" : float(f1_score(labels, predictions, average="macro", zero_division=0)),
      }
      # Append the record to the fit history.
      self.fitHistory.append(record)
      # Log the epoch summary every tenth epoch or on the final epoch.
      if (((epoch + 1) % 10 == 0) or (epoch == epochs - 1)):
        # Emit the epoch summary line.
        self.logger.info("SEAttentionFusion: epoch {}/{} loss = {:.4f}, accuracy = {:.4f}, Macro-F1 = {:.4f}.".format(
          epoch + 1, epochs, record["Loss"], record["Accuracy"], record["MacroF1"]))
    # Switch the gate into evaluation mode for downstream inference.
    self.gate.eval()

  def Predict(self, probabilityStack):
    """
    Fuse the stack through the trained SE attention gate.

    Parameters:
      probabilityStack (numpy.ndarray): (M, N, K) member-major stack.

    Returns:
      tuple: (fusedProbabilities (N, K), None).
    """
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, memberCount, classCount = self._ValidateStack(probabilityStack)
    # Guard against an unfitted gate.
    if (not hasattr(self, "gate")):
      # Raise a descriptive unfitted-state error.
      raise RuntimeError("SEAttentionFusion.Predict was called before Fit.")
    # Build the concatenated prediction feature matrix.
    features = stack.transpose(1, 0, 2).reshape(sampleCount, memberCount * classCount)
    # Convert the features into a float32 tensor.
    featureTensor = torch.from_numpy(features).to(torch.float32)
    # Run the gated fusion under inference mode.
    with torch.inference_mode():
      # Compute the fused probabilities through the gate.
      fused = self.gate(featureTensor).cpu().numpy()
    # Return the fused probabilities without a prediction override.
    return fused, None

  def GetParameters(self):
    """
    Expose the mean SE gates per member and class.

    Returns:
      dict: Mean gate matrix keyed by member name and class index.
    """
    # Guard against an unfitted gate.
    if (not hasattr(self, "gate")):
      # Return an empty parameter dictionary.
      return {}
    # Resolve the validation feature stack cached by the fit.
    stack = getattr(self, "validationStack", None)
    # Guard against a missing cached stack.
    if (stack is None):
      # Return an empty parameter dictionary.
      return {}
    # Validate the cached stack and resolve its dimensions.
    _, sampleCount, memberCount, classCount = self._ValidateStack(stack)
    # Build the concatenated validation feature matrix.
    features = stack.transpose(1, 0, 2).reshape(sampleCount, memberCount * classCount)
    # Convert the features into a float32 tensor.
    featureTensor = torch.from_numpy(features).to(torch.float32)
    # Compute the mean gates over the validation samples.
    with torch.inference_mode():
      # Run the excitation path on the full validation matrix.
      gates = self.gate.excitation(featureTensor).cpu().numpy()
    # Reshape the mean gates into the (M, K) member-class layout.
    gateMatrix = gates.reshape(sampleCount, memberCount, classCount).mean(axis=0)
    # Assemble the member-keyed gate dictionary.
    gateDictionary = {
      memberName: {str(classIndex): round(float(gateMatrix[memberIndex, classIndex]), 6)
                   for classIndex in range(classCount)}
      for (memberIndex, memberName) in enumerate(self.memberNames)}
    # Return the mean gate dictionary.
    return {"MeanGates": gateDictionary}


def BuildFusionMechanism(mechanismName, fusionConfig=None, memberNames=None, numClasses=4, logger=None):
  """
  Construct one fusion mechanism by its configured name.

  Parameters:
    mechanismName (str): One of SoftVoting, HardVoting, GeometricMean,
      RankBorda, Stacking, or SEAttention.
    fusionConfig (dict or None): Fusion section from config.pytorch.yaml.
    memberNames (list or None): Ordered display names of the fused members.
    numClasses (int): Number of classes K.
    logger (logging.Logger or None): Logger for fitting diagnostics.

  Returns:
    FusionMechanism: The constructed mechanism instance.
  """
  # Map every supported mechanism name to its constructor.
  mechanismMap = {
    "SoftVoting"   : SoftVotingFusion,
    "HardVoting"   : HardVotingFusion,
    "GeometricMean": GeometricMeanFusion,
    "RankBorda"    : RankBordaFusion,
    "Stacking"     : StackingFusion,
    "SEAttention"  : SEAttentionFusion,
  }
  # Validate the requested mechanism name against the registry.
  if (mechanismName not in mechanismMap):
    # Raise a descriptive error listing the supported mechanisms.
    raise ValueError(
      "Unknown fusion mechanism '{}'. Available: {}.".format(mechanismName, ", ".join(sorted(mechanismMap.keys()))))
  # Construct the requested mechanism with the shared arguments.
  return mechanismMap[mechanismName](
    fusionConfig=fusionConfig, memberNames=memberNames, numClasses=numClasses, logger=logger)


def ListSupportedMechanisms():
  """
  List every supported fusion mechanism name.

  Returns:
    list[str]: The sorted supported mechanism names.
  """
  # Return the sorted mechanism registry keys.
  return ["SoftVoting", "HardVoting", "GeometricMean", "RankBorda", "Stacking", "SEAttention"]


# ==============================================================================
# FUSION STUDY ENGINE OVER THE TOP-K MODEL-ZOO MEMBERS.
# ==============================================================================


def ResolveFusionMembers(sourceExperimentFolder, fusionConfig, memberOverride, logger):
  """
  Resolve the fusion member names in precedence order.

  The precedence is the CLI override, then the configured Fusion.Members
  list, then the persisted model-zoo TopModels.json of the source folder,
  and finally the discovery of every run label carrying split predictions.

  Parameters:
    sourceExperimentFolder (str): Experiment folder of the finished study.
    fusionConfig (dict): Fusion section from config.pytorch.yaml.
    memberOverride (list or None): CLI-provided member name list.
    logger (logging.Logger): Logger for resolution diagnostics.

  Returns:
    list[str]: The resolved fusion member names.
  """
  # Prefer the CLI override when it carries at least one name.
  if (memberOverride):
    # Return the stripped non-empty override names.
    return [str(name).strip() for name in memberOverride if (str(name).strip())]
  # Prefer the configured member list when it is non-empty.
  configuredMembers = [str(name) for name in fusionConfig.get("Members", []) if (str(name).strip())]
  # Return the configured members when present.
  if (configuredMembers):
    # Log the configured resolution.
    logger.info("Fusion members resolved from the configuration: {}.".format(configuredMembers))
    # Return the configured member names.
    return configuredMembers
  # Resolve the persisted top-K selection of a model-zoo study.
  topModelsPath = os.path.join(sourceExperimentFolder, "Aggregated", "TopModels.json")
  # Use the persisted selection when it exists.
  if (os.path.isfile(topModelsPath)):
    # Load the persisted top-model selection.
    topModels = ReadJsonFile(topModelsPath).get("TopModels", [])
    # Return the persisted selection when it carries members.
    if (topModels):
      # Log the persisted resolution.
      logger.info("Fusion members resolved from the model-zoo ranking: {}.".format(topModels))
      # Return the persisted top models.
      return [str(name) for name in topModels]
  # Fall back to the discovery of every run label with split predictions.
  discovered = []
  # Iterate over every member folder directly inside the source study folder.
  for name in sorted(os.listdir(sourceExperimentFolder)):
    # Resolve the member's validation predictions path.
    validationPredictionPath = os.path.join(sourceExperimentFolder, name, "Val", "Predictions.csv")
    # Collect the member when it carries a validation predictions artifact.
    if (os.path.isfile(validationPredictionPath)):
      # Collect the discovered member name.
      discovered.append(name)
  # Raise an actionable error when the discovery found nothing.
  if (not discovered):
    # Raise the empty-discovery error.
    raise FileNotFoundError(
      "No validation predictions discovered inside '{}'; nothing to fuse.".format(sourceExperimentFolder))
  # Log the discovery fallback.
  logger.info("Fusion members resolved by discovery: {}.".format(discovered))
  # Return the discovered member names.
  return discovered


def LoadMemberStack(sourceExperimentFolder, memberNames, splitName, logger):
  """
  Load and align the per-member prediction artifacts of one split.

  Every member model of the model-zoo study owns one complete experiment
  folder directly inside the study folder, so the per-member split
  artifacts live at ``{studyFolder}/{Member}/{SplitFolder}/`` where the
  split folder follows the main pipeline convention (``Val`` and ``Test``).

  Parameters:
    sourceExperimentFolder (str): Study folder of the finished model zoo.
    memberNames (list[str]): Fusion member names in stack order.
    splitName (str): "Val" or "Test".
    logger (logging.Logger): Logger for loading diagnostics.

  Returns:
    tuple: (probabilityStack (M, N, K), yTrue (N,), filenames list,
    classNames list or None, numClasses int).
  """
  # Allocate the per-member prediction frames.
  frames = []
  # Resolve the class names once from the first member carrying them.
  classNames = None
  # Iterate over every fusion member.
  for memberName in memberNames:
    # Resolve the member's split predictions path.
    predictionPath = os.path.join(sourceExperimentFolder, memberName, splitName, "Predictions.csv")
    # Guard against a missing predictions artifact.
    if (not os.path.isfile(predictionPath)):
      # Raise an actionable missing-artifact error.
      raise FileNotFoundError(
        "Member '{}' carries no '{}/Predictions.csv' inside '{}'. Re-run the member or correct the name.".format(
          memberName, splitName, sourceExperimentFolder))
    # Load the member's predictions frame.
    frame = pd.read_csv(predictionPath)
    # Collect the loaded frame.
    frames.append(frame)
    # Resolve the class names from the member's evaluation state pickle.
    statePath = os.path.join(sourceExperimentFolder, memberName, splitName, "EvaluationState.p")
    # Read the state when the artifact exists and the names are missing.
    if ((classNames is None) and (os.path.isfile(statePath))):
      # Load the pickled evaluation state.
      state = LoadPickleFile(statePath)
      # Persist the state's class names when present.
      classNames = state.get("ClassNames") or None
  # Resolve the reference filename column of the first member.
  referenceFilenames = frames[0]["Filename"].astype(str).tolist()
  # Verify the filename alignment of every further member.
  for (memberName, frame) in zip(memberNames[1:], frames[1:]):
    # Resolve this member's filename column.
    memberFilenames = frame["Filename"].astype(str).tolist()
    # Raise an actionable alignment error on any mismatch.
    if (memberFilenames != referenceFilenames):
      # Raise the descriptive mismatch error.
      raise ValueError(
        "Member '{}' has a misaligned filename column in the {} split; the fusion requires identical sample order across members.".format(
          memberName, splitName))
  # Resolve the reference label column of the first member.
  referenceLabels = frames[0]["True"].to_numpy(dtype=np.int64)
  # Verify the label alignment of every further member.
  for (memberName, frame) in zip(memberNames[1:], frames[1:]):
    # Resolve this member's label column.
    memberLabels = frame["True"].to_numpy(dtype=np.int64)
    # Raise an actionable alignment error on any mismatch.
    if (not np.array_equal(memberLabels, referenceLabels)):
      # Raise the descriptive mismatch error.
      raise ValueError(
        "Member '{}' has a misaligned label column in the {} split; the fusion requires identical labels across members.".format(
          memberName, splitName))
  # Resolve the probability columns of the first member.
  probabilityColumns = [column for column in frames[0].columns if (column.startswith("Prob"))]
  # Resolve the number of fused classes.
  numClasses = len(probabilityColumns)
  # Guard against a missing probability column set.
  if (numClasses == 0):
    # Raise an actionable probability-column error.
    raise ValueError("Member predictions carry no Prob columns; nothing to fuse.")
  # Collect every member's probability matrix into the member-major stack.
  matrices = [frame[["Prob{}".format(classIndex) for classIndex in range(numClasses)]].to_numpy(dtype=np.float64)
              for frame in frames]
  # Assemble the member-major probability stack.
  probabilityStack = np.stack(matrices, axis=0)
  # Log the loaded stack summary.
  logger.info("Fusion input [{}]: {} members x {} samples x {} classes aligned by filename.".format(
    splitName, len(memberNames), probabilityStack.shape[1], numClasses))
  # Return the stack, labels, filenames, class names, and class count.
  return probabilityStack, referenceLabels, referenceFilenames, classNames, numClasses


def WriteMemberProbabilityTable(probabilityStack, fusedProbabilities, fusedPredictions, yTrue, filenames, memberNames,
                                splitName, outputFolder):
  """
  Export the per-sample member and fused probability table of one mechanism.

  The table extends the standard fusion input contract (Filename, True,
  Pred, ProbK) with every member's probability columns and the fused
  probability columns, so the per-sample fusion diagnostics stay available
  next to the unified split interpretation bundle.

  Parameters:
    probabilityStack (numpy.ndarray): (M, N, K) member probability stack.
    fusedProbabilities (numpy.ndarray): (N, K) fused probability matrix.
    fusedPredictions (numpy.ndarray): (N,) fused class predictions.
    yTrue (numpy.ndarray): (N,) integer true labels.
    filenames (list): Sample file names in row order.
    memberNames (list[str]): Fusion member names in stack order.
    splitName (str): Split display name ("Val" or "Test").
    outputFolder (str): Split folder receiving the table.

  Returns:
    None
  """
  # Resolve the number of fused classes.
  numClasses = fusedProbabilities.shape[1]
  # Assemble the per-sample table with the shared contract columns.
  table = {
    "Filename": filenames,
    "True"    : np.asarray(yTrue, dtype=np.int64),
    "Pred"    : np.asarray(fusedPredictions, dtype=np.int64),
  }
  # Extend the table with every member's probability columns.
  for (memberIndex, memberName) in enumerate(memberNames):
    # Copy this member's probability columns into the table.
    for classIndex in range(numClasses):
      # Add one member probability column.
      table["{}_Prob{}".format(memberName, classIndex)] = probabilityStack[memberIndex][:, classIndex]
  # Extend the table with the fused probability columns.
  for classIndex in range(numClasses):
    # Add one fused probability column.
    table["Fused_Prob{}".format(classIndex)] = fusedProbabilities[:, classIndex]
  # Persist the per-sample member-and-fused probability table.
  pd.DataFrame(table).to_csv(os.path.join(outputFolder, "{}MemberProbabilities.csv".format(splitName)), index=False)


def EvaluateFusedSplit(fusedProbabilities, fusedPredictions, yTrue, filenames, memberNames, probabilityStack,
                       splitName, mechanismName, outputFolder, classNames, visualizationConfig, statisticsConfig,
                       statisticsSeed):
  """
  Evaluate one fused split and persist its complete interpretation bundle.

  The bundle is written by the unified interpretation exporter shared with
  the main pipeline and the model-zoo study (the same artifact names, the
  same HMB metrics and figures, the same per-sample predictions contract),
  extended by the per-sample member-and-fused probability table.

  Parameters:
    fusedProbabilities (numpy.ndarray): (N, K) fused probability matrix.
    fusedPredictions (numpy.ndarray or None): Optional prediction override.
    yTrue (numpy.ndarray): (N,) integer true labels.
    filenames (list): Sample file names in row order.
    memberNames (list[str]): Fusion member names for the extras table.
    probabilityStack (numpy.ndarray): (M, N, K) member probability stack.
    splitName (str): "Val" or "Test".
    mechanismName (str): Display name of the fusion mechanism.
    outputFolder (str): Split folder receiving the artifacts.
    classNames (list): Class display names.
    visualizationConfig (dict): Visualization section from config.pytorch.yaml.
    statisticsConfig (dict): StatisticalValidation section from
      config.pytorch.yaml.
    statisticsSeed (int): Bootstrap random seed.

  Returns:
    dict: The split ranking record with CamelCase keys.
  """
  # Resolve the effective fused predictions (override or probability argmax).
  effectivePredictions = (np.asarray(fusedPredictions, dtype=np.int64)
                          if (fusedPredictions is not None) else np.asarray(fusedProbabilities).argmax(axis=1))
  # Export the complete unified interpretation bundle of the fused split
  # (the same artifact set as the main pipeline's evaluation step plus the
  # probability-level extras).
  record = WriteSplitInterpretation(
    fusedProbabilities, yTrue, filenames, classNames, splitName, mechanismName, outputFolder,
    visualizationConfig, statisticsConfig, statisticsSeed, predictionOverride=effectivePredictions)
  # Export the per-sample member-and-fused probability table of this mechanism.
  WriteMemberProbabilityTable(
    probabilityStack, fusedProbabilities, effectivePredictions, yTrue, filenames, memberNames,
    splitName, outputFolder)
  # Return the split ranking record.
  return record


def RunFusionStudy(sourceExperimentFolder, fullConfig, memberOverride=None, mechanismOverride=None, options=None):
  """
  Execute the complete fusion study over the top-K members.

  Parameters:
    sourceExperimentFolder (str): Experiment folder of the finished
      model-zoo study (or any study carrying per-run split predictions).
    fullConfig (dict): The complete parsed configuration dictionary.
    memberOverride (list or None): CLI-provided member name list.
    mechanismOverride (list or None): CLI-provided mechanism name list.
    options (dict or None): Branch toggles with CamelCase keys
      ("ResourceMonitoring").

  Returns:
    dict: The complete fusion study report dictionary.
  """
  # Resolve the branch options with safe defaults.
  options = options or {}
  # Resolve the fusion configuration section.
  fusionConfig = fullConfig.get("Fusion", {})
  # Resolve the results root exactly like the model-zoo study does.
  resultsRoot = ResolveStudyResultsRoot(fullConfig)
  # Resolve the shared statistical bootstrap seed.
  statisticsSeed = ResolveStatisticsSeed(fullConfig)
  # Create the single timestamped fusion study folder with its Aggregated subfolder.
  fusionFolder = MakeStudyFolder("ViT-ModelZoo-Fusion", resultsRoot=resultsRoot)
  # Configure the dual console-file logger once for the whole study.
  logger = SetupLogging(fusionFolder)
  # Resolve the fusion members.
  memberNames = ResolveFusionMembers(sourceExperimentFolder, fusionConfig, memberOverride, logger)
  # Log the fusion study header.
  logger.info("=== Fusion study: members {} | source '{}' | output '{}' ===".format(
    memberNames, sourceExperimentFolder, fusionFolder))
  # Resolve the fusion mechanisms from the override or the configuration.
  mechanisms = ([str(name).strip() for name in mechanismOverride if (str(name).strip())]
                if (mechanismOverride) else [str(name) for name in
                                             fusionConfig.get("Mechanisms", ListSupportedMechanisms())])
  # Validate every requested mechanism name against the registry.
  supportedMechanisms = ListSupportedMechanisms()
  # Guard against unsupported mechanism names.
  for mechanismName in mechanisms:
    # Raise a descriptive error for unknown mechanisms.
    if (mechanismName not in supportedMechanisms):
      # Raise the actionable mechanism error.
      raise ValueError(
        "Unknown fusion mechanism '{}'. Available: {}.".format(mechanismName, ", ".join(supportedMechanisms)))
  # Load the aligned validation and test probability stacks.
  (validationStack, validationLabels, validationFilenames, classNames, numClasses) = LoadMemberStack(
    sourceExperimentFolder, memberNames, "Val", logger)
  # Load the aligned test probability stack.
  (testStack, testLabels, testFilenames, _, _) = LoadMemberStack(
    sourceExperimentFolder, memberNames, "Test", logger)
  # Resolve the class display names with an indexed fallback.
  classDisplayNames = list(classNames) if (classNames) else ["Class {}".format(index) for index in range(numClasses)]
  # Resolve the statistical configuration section.
  statisticsConfig = fullConfig.get("StatisticalValidation", {})
  # Resolve the visualization configuration section.
  visualizationConfig = fullConfig.get("Visualization", {})
  # Resolve the resource monitoring flag.
  resourceMonitoringEnabled = options.get("ResourceMonitoring", True)
  # Evaluate every member standalone on both splits for the comparison table.
  memberRecords = []
  # Iterate over every fusion member.
  for (memberIndex, memberName) in enumerate(memberNames):
    # Resolve the member's test predictions and probabilities.
    memberTestProbabilities = testStack[memberIndex]
    # Resolve the member's test predictions.
    memberTestPredictions = memberTestProbabilities.argmax(axis=1)
    # Bootstrap the member's test accuracy interval.
    memberBootstrap = BootstrapConfidenceInterval(
      (testLabels == memberTestPredictions).astype(float).tolist(),
      numSamples=int(statisticsConfig.get("BootstrapSamples", 10000)),
      seed=statisticsSeed)
    # Resolve the member's validation summary metrics.
    memberValidationPredictions = validationStack[memberIndex].argmax(axis=1)
    # Assemble the member comparison record with the pipeline metric helpers.
    memberRecords.append({
      "Name"                 : memberName,
      "Kind"                 : "Member",
      "ValidationAccuracy"   : float(accuracy_score(validationLabels, memberValidationPredictions)),
      "ValidationMacroF1"    : float(
        f1_score(validationLabels, memberValidationPredictions, average="macro", zero_division=0)),
      "TestAccuracy"         : float(accuracy_score(testLabels, memberTestPredictions)),
      "TestMacroF1"          : float(f1_score(testLabels, memberTestPredictions, average="macro", zero_division=0)),
      "TestRocAuc"           : (
        float(roc_auc_score(testLabels, memberTestProbabilities, multi_class="ovr", average="macro"))
        if (len(np.unique(testLabels)) > 1) else None),
      "TestAccuracyBootstrap": memberBootstrap,
    })
    # Log the member standalone summary.
    logger.info("Member {}: test accuracy = {:.4f}, Macro-F1 = {:.4f}.".format(
      memberName, memberRecords[-1]["TestAccuracy"], memberRecords[-1]["TestMacroF1"]))
  # Resolve the best member by the test Macro-F1 for the significance tests.
  bestMemberRecord = max(memberRecords, key=lambda record: record["TestMacroF1"])
  # Log the best member resolution.
  logger.info(
    "Best member by test Macro-F1: {} ({:.4f}).".format(bestMemberRecord["Name"], bestMemberRecord["TestMacroF1"]))
  # Allocate the mechanism report records.
  mechanismRecords = []
  # Iterate over every configured fusion mechanism.
  for mechanismName in mechanisms:
    # Log the mechanism startup.
    logger.info(
      "Fusion mechanism '{}': fitting on the validation probabilities of {}.".format(mechanismName, memberNames))
    # Resolve the mechanism's dedicated artifact subfolders.
    trainFolder = os.path.join(fusionFolder, "Train", mechanismName)
    # Resolve the validation subfolder.
    validationFolder = os.path.join(fusionFolder, "Val", mechanismName)
    # Resolve the test subfolder.
    testFolder = os.path.join(fusionFolder, "Test", mechanismName)
    # Create the mechanism subfolders.
    for folder in [trainFolder, validationFolder, testFolder]:
      # Create one mechanism subfolder.
      os.makedirs(folder, exist_ok=True)
    # Allocate the per-mechanism resource monitor.
    resourceMonitor = None
    # Start the monitor when the branch is enabled.
    if (resourceMonitoringEnabled):
      # Construct the monitor writing into the mechanism Train subfolder.
      resourceMonitor = ResourceMonitor(
        trainFolder, config=fullConfig.get("ResourceMonitoring", {}), logger=logger, label=mechanismName)
      # Start the background sampling thread.
      resourceMonitor.Start()
    # Construct the fusion mechanism from the registry.
    mechanism = BuildFusionMechanism(
      mechanismName, fusionConfig=fusionConfig, memberNames=memberNames, numClasses=numClasses, logger=logger)
    # Mark the fit phase for the resource monitor.
    if (resourceMonitor is not None):
      # Begin the named fit phase.
      resourceMonitor.BeginPhase("Fit")
    # Fit the mechanism on the validation probability stack.
    mechanism.Fit(validationStack, validationLabels)
    # Close the fit phase for the resource monitor.
    if (resourceMonitor is not None):
      # End the named fit phase.
      resourceMonitor.EndPhase("Fit")
    # Mark the evaluation phase for the resource monitor.
    if (resourceMonitor is not None):
      # Begin the named evaluation phase.
      resourceMonitor.BeginPhase("Evaluation")
    # Fuse the validation stack.
    fusedValidationProbabilities, fusedValidationPredictions = mechanism.Predict(validationStack)
    # Fuse the test stack.
    fusedTestProbabilities, fusedTestPredictions = mechanism.Predict(testStack)
    # Evaluate the fused validation split with the unified interpretation bundle.
    validationMetrics = EvaluateFusedSplit(
      fusedValidationProbabilities, fusedValidationPredictions, validationLabels, validationFilenames,
      memberNames, validationStack, "Val", mechanismName, validationFolder, classDisplayNames,
      visualizationConfig, statisticsConfig, statisticsSeed)
    # Evaluate the fused test split with the unified interpretation bundle.
    testMetrics = EvaluateFusedSplit(
      fusedTestProbabilities, fusedTestPredictions, testLabels, testFilenames,
      memberNames, testStack, "Test", mechanismName, testFolder, classDisplayNames,
      visualizationConfig, statisticsConfig, statisticsSeed)
    # Close the evaluation phase for the resource monitor.
    if (resourceMonitor is not None):
      # End the named evaluation phase.
      resourceMonitor.EndPhase("Evaluation")
    # Stop the resource monitor and persist its integrated profile.
    resourceProfile = None
    if (resourceMonitor is not None):
      # Stop the background sampling thread.
      resourceMonitor.Stop()
      # Persist the integrated resource profile.
      resourceMonitor.WriteProfile()
      # Log the one-line resource summary.
      resourceMonitor.LogSummary()
      # Resolve the profile dictionary for the mechanism report.
      resourceProfile = resourceMonitor.BuildProfile()
    # Plot the fitting trajectory into the mechanism Train subfolder.
    PlotFitCurve(mechanism.fitHistory, trainFolder,
                 fileName="FitCurve.{}".format(visualizationConfig.get("Format", "png")),
                 dpi=int(visualizationConfig.get("Dpi", 720)))
    # Resolve the learned mechanism parameters.
    parameters = mechanism.GetParameters()
    # Plot the member weights when the mechanism exposes them.
    if ("Weights" in parameters):
      # Render the weight bar chart.
      PlotFusionWeights(parameters["Weights"], trainFolder,
                        fileName="FusionWeights.{}".format(visualizationConfig.get("Format", "png")),
                        dpi=int(visualizationConfig.get("Dpi", 720)))
    # Plot the SE gate heatmap when the mechanism exposes the gates.
    if ("MeanGates" in parameters):
      # Resolve the (M, K) mean gate matrix from the parameter dictionary.
      gateMatrix = np.asarray(
        [[parameters["MeanGates"][memberName][str(classIndex)] for classIndex in range(numClasses)]
         for memberName in memberNames], dtype=np.float64)
      # Render the gate heatmap.
      PlotSEGateHeatmap(gateMatrix, memberNames, classDisplayNames, trainFolder,
                        fileName="SEGateHeatmap.{}".format(visualizationConfig.get("Format", "png")),
                        dpi=int(visualizationConfig.get("Dpi", 720)))
    # Persist the reusable fusion state as a pickle.
    SavePickleFile(os.path.join(trainFolder, "FusionState.p"), {
      "Mechanism"        : mechanismName,
      "Members"          : memberNames,
      "Parameters"       : parameters,
      "FitHistory"       : mechanism.fitHistory,
      "ValidationMetrics": validationMetrics,
      "TestMetrics"      : testMetrics,
    })
    # Log the mechanism test summary.
    logger.info("Fusion mechanism '{}': test accuracy = {:.4f} (95% CI {:.4f} to {:.4f}), Macro-F1 = {:.4f}.".format(
      mechanismName, testMetrics["Accuracy"], testMetrics["AccuracyBootstrap"]["Lower"],
      testMetrics["AccuracyBootstrap"]["Upper"], testMetrics["MacroF1"]))
    # Assemble the mechanism report record.
    mechanismRecords.append({
      "Name"                 : mechanismName,
      "Kind"                 : "Fusion",
      "ValidationAccuracy"   : validationMetrics["Accuracy"],
      "ValidationMacroF1"    : validationMetrics["MacroF1"],
      "TestAccuracy"         : testMetrics["Accuracy"],
      "TestMacroF1"          : testMetrics["MacroF1"],
      "TestRocAuc"           : testMetrics["RocAuc"],
      "TestBrierScore"       : testMetrics["BrierScore"],
      "TestEce"              : testMetrics["ExpectedCalibrationError"],
      "TestAccuracyBootstrap": testMetrics["AccuracyBootstrap"],
      "Parameters"           : parameters,
      "ResourceProfile"      : resourceProfile,
    })
    # Persist the mechanism report JSON inside the mechanism Train subfolder.
    DumpJsonFile(os.path.join(trainFolder, "MechanismReport.json"), mechanismRecords[-1])
  # Resolve the Aggregated subfolder of the fusion folder.
  aggregatedFolder = os.path.join(fusionFolder, "Aggregated")
  # Assemble the combined comparison records (members plus mechanisms).
  comparisonRecords = memberRecords + mechanismRecords
  # Persist the comparison table as a CSV file.
  pd.DataFrame([{key: value for (key, value) in record.items() if (key != "ResourceProfile")}
                for record in comparisonRecords]).to_csv(os.path.join(aggregatedFolder, "FusionComparison.csv"),
                                                         index=False)
  # Resolve the best mechanism by the test Macro-F1.
  bestMechanismRecord = max(mechanismRecords, key=lambda record: record["TestMacroF1"])
  # Log the best mechanism resolution.
  logger.info("Best fusion mechanism by test Macro-F1: {} ({:.4f} vs best member {} at {:.4f}).".format(
    bestMechanismRecord["Name"], bestMechanismRecord["TestMacroF1"], bestMemberRecord["Name"],
    bestMemberRecord["TestMacroF1"]))
  # Allocate the significance test records.
  statisticalTests = []
  # Resolve the light bootstrap count for the pairwise tests.
  pairwiseBootstrapSamples = int(statisticsConfig.get("PairwiseBootstrapSamples", 1000))
  # Resolve the best member's test correctness and probability matrix.
  bestMemberIndex = memberNames.index(bestMemberRecord["Name"])
  # Compare every mechanism against the best member.
  for record in mechanismRecords:
    # Load the mechanism's evaluation state for the exact predictions.
    mechanismState = LoadPickleFile(os.path.join(fusionFolder, "Test", record["Name"], "EvaluationState.p"))
    # Resolve the mechanism's correctness vector.
    mechanismCorrect = (mechanismState["yTrue"] == mechanismState["yPred"]).astype(int).tolist()
    # Resolve the best member's correctness vector.
    memberCorrect = (testLabels == testStack[bestMemberIndex].argmax(axis=1)).astype(int).tolist()
    # Build the mechanism-versus-best-member comparison record.
    comparison = CompareClassifiers(
      record["Name"], mechanismCorrect,
      bestMemberRecord["Name"], memberCorrect,
      yTrue=testLabels, probabilitiesA=mechanismState["Probabilities"],
      probabilitiesB=testStack[bestMemberIndex],
      confidenceLevel=float(statisticsConfig.get("ConfidenceLevel", 0.95)),
      numSamples=pairwiseBootstrapSamples,
      seed=statisticsSeed)
    # Append the comparison to the test records.
    statisticalTests.append(comparison)
    # Log the comparison summary lines.
    for line in FormatClassifierComparison(comparison):
      # Log one summary line.
      logger.info("Fusion test - {}".format(line))
  # Compute the pairwise prediction agreement between members on the test split.
  memberPredictions = [testStack[memberIndex].argmax(axis=1) for memberIndex in range(len(memberNames))]
  # Allocate the agreement matrix.
  agreementMatrix = np.zeros((len(memberNames), len(memberNames)), dtype=np.float64)
  # Fill every agreement cell.
  for rowIndex in range(len(memberNames)):
    # Iterate over the column members.
    for columnIndex in range(len(memberNames)):
      # Store the pairwise prediction agreement rate.
      agreementMatrix[rowIndex, columnIndex] = float(
        np.mean(memberPredictions[rowIndex] == memberPredictions[columnIndex]))
  # Plot the pairwise member agreement heatmap.
  PlotAgreementMatrix(agreementMatrix, memberNames, aggregatedFolder,
                      fileName="MemberAgreementMatrix.{}".format(
                        visualizationConfig.get("Format", "png")),
                      dpi=int(visualizationConfig.get("Dpi", 720)))
  # Plot the fused-versus-member comparison figure.
  PlotFusionComparison(comparisonRecords, aggregatedFolder,
                       fileName="FusionComparison.{}".format(
                         visualizationConfig.get("Format", "png")),
                       dpi=int(visualizationConfig.get("Dpi", 720)))
  # Plot the resource comparison across the mechanisms.
  resourceRecords = [record for record in mechanismRecords if (record.get("ResourceProfile") is not None)]
  # Plot only when at least one resource profile exists.
  if (resourceRecords):
    # Render the mechanism time-and-energy comparison.
    PlotResourceProfile(
      [record["ResourceProfile"] for record in resourceRecords], aggregatedFolder,
      fileName="ResourceProfileComparison.{}".format(visualizationConfig.get("Format", "png")),
      dpi=int(visualizationConfig.get("Dpi", 720)))
  # Assemble the complete fusion study report.
  report = {
    "FusionFolder"                : fusionFolder,
    "SourceExperimentFolder"      : sourceExperimentFolder,
    "Members"                     : memberNames,
    "Mechanisms"                  : mechanisms,
    "MemberRecords"               : memberRecords,
    "MechanismRecords"            : mechanismRecords,
    "BestMember"                  : bestMemberRecord["Name"],
    "BestMechanism"               : bestMechanismRecord["Name"],
    "BestMechanismBeatsBestMember": bool(bestMechanismRecord["TestMacroF1"] > bestMemberRecord["TestMacroF1"]),
    "MemberAgreementMatrix"       : agreementMatrix.tolist(),
    "StatisticalTests"            : statisticalTests,
  }
  # Persist the complete fusion study report JSON.
  DumpJsonFile(os.path.join(aggregatedFolder, "FusionReport.json"), report)
  # Persist the statistical tests JSON separately.
  DumpJsonFile(os.path.join(aggregatedFolder, "FusionStatisticalTests.json"), statisticalTests)
  # Write the fusion-level metadata snapshot.
  WriteRunMetadata(fusionFolder, {
    "Study"                 : "Fusion",
    "SourceExperimentFolder": sourceExperimentFolder,
    "Members"               : memberNames,
    "Mechanisms"            : mechanisms,
    "BestMember"            : bestMemberRecord["Name"],
    "BestMechanism"         : bestMechanismRecord["Name"],
  })
  # Log the study completion.
  logger.info("Fusion study complete: {} mechanism(s) evaluated in '{}'; best mechanism = {} ({} best member).".format(
    len(mechanismRecords), fusionFolder, bestMechanismRecord["Name"],
    "beats" if (report["BestMechanismBeatsBestMember"]) else "does not beat"))
  # Return the complete fusion study report.
  return report


def ResolveZooFolder(fullConfig, logger=None):
  """
  Resolve the finished model-zoo study folder feeding the fusion study.

  The folder comes from the ``Fusion.ZooFolder`` key of the configuration.
  When the key is empty, the newest ``ViT-ModelZoo_<Timestamp>`` folder under
  the resolved study results root (``Project.ResultsRoot`` or the parent of
  ``OutputDir``) is discovered automatically, so the fusion study runs with
  the most recent model-zoo output without any command-line argument.

  Parameters:
    fullConfig (dict): The complete parsed configuration dictionary.
    logger (logging.Logger or None): Optional logger for discovery messages.

  Returns:
    str: The resolved model-zoo study folder path.
  """
  # Resolve the fusion configuration section.
  fusionConfig = fullConfig.get("Fusion", {})
  # Resolve the configured zoo folder override.
  configuredFolder = fusionConfig.get("ZooFolder", None)
  # Return the explicitly configured folder when present.
  if (configuredFolder):
    # Validate that the configured folder exists.
    if (not os.path.isdir(str(configuredFolder))):
      # Raise an informative error naming the configured path.
      raise FileNotFoundError(
        "The configured Fusion.ZooFolder '{}' does not exist. Point it to a finished model-zoo study folder or "
        "leave it null to discover the newest ViT-ModelZoo_<Timestamp> folder automatically.".format(
          configuredFolder))
    # Return the configured zoo folder as a string.
    return str(configuredFolder)
  # Resolve the shared study results root exactly like the model-zoo study.
  resultsRoot = ResolveStudyResultsRoot(fullConfig)
  # Collect every model-zoo study folder under the results root.
  zooCandidates = sorted(
    [candidate for candidate in Path(resultsRoot).glob("ViT-ModelZoo_*") if (candidate.is_dir())],
    key=lambda candidate: candidate.name,
  )
  # Raise an informative error when no finished zoo folder was found.
  if (not zooCandidates):
    # Raise the discovery failure.
    raise FileNotFoundError(
      "No 'ViT-ModelZoo_<Timestamp>' study folder was found under '{}'. Run AltPhase1_ModelZooIndividualExperiments "
      "first or point Fusion.ZooFolder at a finished model-zoo study folder.".format(resultsRoot))
  # Resolve the newest candidate (the timestamp suffix sorts by name).
  newestFolder = zooCandidates[-1]
  # Log the automatic discovery when a logger is available.
  if (logger is not None):
    # Log the resolved folder and the number of candidates.
    logger.info("Automatically resolved the model-zoo study folder '{}' (newest of {}).".format(
      newestFolder, len(zooCandidates)))
  # Return the discovered zoo folder as a string.
  return str(newestFolder)


# ==============================================================================
# ALTPHASE 2 EXECUTION ENTRY POINT.
# ==============================================================================


if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the top-K fusion study phase.")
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
    description="ViT Pipeline AltPhase2 - Top-K Fusion Study: fuses the top-K model-zoo members' prediction "
                "probabilities with the configured mechanisms (SoftVoting, HardVoting, GeometricMean, RankBorda, "
                "Stacking, and the Squeeze-and-Excitation attention gate), each with the same interpretation "
                "bundle as the main pipeline plus the probability-level extras, followed by the aggregated "
                "comparison and the McNemar significance tests against the best member. Every setting is read "
                "from config.pytorch.yaml exactly like the other phases.")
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

  # Resolve the finished model-zoo study folder from the configuration
  # (Fusion.ZooFolder, or the automatic discovery of the newest study folder).
  zooFolder = ResolveZooFolder(config)

  # Print the study banner.
  fprint("=" * 60)
  # Print the study title.
  fprint("Top-K Fusion Study (prediction-probability fusion)")
  # Print the configuration path.
  fprint(f"Config: {Path(args.config)}")
  # Print the source zoo folder.
  fprint(f"Zoo Folder: {zooFolder}")
  # Print the study banner separator.
  fprint("=" * 60)

  # Execute the complete fusion study over the top-K members with every
  # member, mechanism, and monitoring setting from the configuration.
  report = RunFusionStudy(zooFolder, config, memberOverride=None,
                          mechanismOverride=None, options=options)

  # Print the final summary for the user.
  fprint("=" * 60)
  # Print the best mechanism resolution.
  fprint("Best fusion mechanism: {} ({} the best member {})".format(
    report["BestMechanism"], "beats" if (report["BestMechanismBeatsBestMember"]) else "does not beat",
    report["BestMember"]))
  # Print the fusion folder for reference.
  fprint("Fusion study artifacts: {}".format(report["FusionFolder"]))
  # Print the completion line.
  fprint("Fusion study complete.")
