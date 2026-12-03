# ==============================================================================
# PHASE 12 - ABLATION EFFECT DECOMPOSITION.
# ==============================================================================
# Matched-pair factor analysis of the experiment grid collected in
# RawResults.csv. The phase isolates the marginal effect of every configured
# factor (the model, the optimizer, the batch size, and the loss function -
# exactly the factors the main pipeline encodes into the experiment names) by
# grouping the experiment records into matched contexts: within a context every
# factor except the studied one is identical, so the difference between two
# factor values inside the same context isolates that single factor. For every
# matched factor pair the seed runs are paired by their run names, the per-seed
# metric deltas are bootstrapped into a confidence interval of the mean effect,
# and the comparison is flagged significant when the interval excludes zero.
# Comparisons sharing fewer than AblationEffect.MinSeedsForCI seed runs keep
# their mean delta but are reported without a confidence interval (a single
# shared seed cannot bound the mean, so such comparisons are never flagged
# significant). The phase closes with the per-comparison forest plots (one per
# factor), the per-factor pooled means of every factor value, and the
# aggregated summary.
# All knobs come from the optional AblationEffect section of
# config.pytorch.yaml (every key defaults to a sensible value, so the section
# can be omitted entirely).

# Import the argparse module for command-line interface.
import argparse
# Import the json module for the summary serialization.
import json
# Import the matplotlib plotting interface.
import matplotlib.pyplot as plt
# Import NumPy for numerical array operations.
import numpy
# Import the operating system module for filesystem paths.
import os
# Import the pandas library for tabular outputs.
import pandas
# Import the pandas library under the conventional alias.
import pandas as pd
# Import the textwrap module for wrapping long strings.
import textwrap
# Import the HMB initializations used by the pipeline phases.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the HMB figure-saving helper.
from HMB.PlotsHelper import SaveMatplotlibFigure
# Import the HMB console printer and configuration reader.
from HMB.Utils import fprint, ReadProjectConfig
# Import the pathlib module for filesystem paths.
from pathlib import Path


# Define the function to collect the matched comparisons of one factor.
def CollectMatchedComparisons(recordsFrame, factorKey, metricKey, otherFactorKeys):
  r'''
  Group the experiment records into matched contexts and pair the factor values.

  A context fixes every factor except the studied one, so comparing two factor
  values inside the same context isolates the marginal effect of the studied
  factor. The seed runs of the two values are paired by their run names and the
  per-seed metric deltas are returned with the paired bootstrap statistics.
  '''
  # Initialize the list holding the matched comparison rows.
  comparisonRows = []
  # Group the records by the context of the remaining factors.
  contextGroups = recordsFrame.groupby(otherFactorKeys, sort=True, dropna=False) \
    if (len(otherFactorKeys) > 0) else [(None, recordsFrame)]
  # Iterate over every matched context group.
  for contextKey, contextFrame in contextGroups:
    # Resolve the human-readable context description.
    contextDescription = " | ".join(
      "{}={}".format(factorName, value) for factorName, value in
      zip(otherFactorKeys, (contextKey if (isinstance(contextKey, tuple)) else (contextKey,)))) \
      if (len(otherFactorKeys) > 0) else "AllExperiments"
    # Resolve the distinct factor values available inside the context.
    contextValues = sorted(contextFrame[factorKey].dropna().unique().tolist(), key=str)
    # Iterate over every unordered pair of factor values inside the context.
    for valueIndex in range(len(contextValues)):
      # Iterate over the second factor value of the pair.
      for secondIndex in range(valueIndex + 1, len(contextValues)):
        # Resolve the two compared factor values.
        valueA, valueB = str(contextValues[valueIndex]), str(contextValues[secondIndex])
        # Collect the records of the first factor value.
        recordsA = contextFrame[contextFrame[factorKey].astype(str) == valueA]
        # Collect the records of the second factor value.
        recordsB = contextFrame[contextFrame[factorKey].astype(str) == valueB]
        # Resolve the run names shared by the two factor values.
        sharedRuns = sorted(set(recordsA["RunName"].astype(str)) & set(recordsB["RunName"].astype(str)))
        # Skip the pair when no shared seed run exists.
        if (not sharedRuns):
          # Continue to the next pair of factor values.
          continue
        # Initialize the lists holding the paired metric values.
        metricAValues, metricBValues = [], []
        # Iterate over every shared seed run of the pair.
        for runName in sharedRuns:
          # Resolve the metric value of the first factor value.
          metricA = recordsA.loc[recordsA["RunName"].astype(str) == runName, metricKey]
          # Resolve the metric value of the second factor value.
          metricB = recordsB.loc[recordsB["RunName"].astype(str) == runName, metricKey]
          # Skip the run when either metric value is missing.
          if ((len(metricA) == 0) or (len(metricB) == 0)
              or (pandas.isna(metricA.iloc[0])) or (pandas.isna(metricB.iloc[0]))):
            # Continue to the next shared run.
            continue
          # Append the paired metric values of the run.
          metricAValues.append(float(metricA.iloc[0]))
          # Append the paired metric values of the run.
          metricBValues.append(float(metricB.iloc[0]))
        # Skip the pair when no complete paired run survived.
        if (not metricAValues):
          # Continue to the next pair of factor values.
          continue
        # Convert the paired metric values into NumPy arrays.
        metricAArray = numpy.asarray(metricAValues, dtype=numpy.float64)
        # Convert the paired metric values into NumPy arrays.
        metricBArray = numpy.asarray(metricBValues, dtype=numpy.float64)
        # Compute the per-seed metric deltas of the pair (B versus A).
        deltaArray = metricBArray - metricAArray
        # Append the matched comparison row.
        comparisonRows.append({
          "Factor"    : factorKey,
          "Context"   : contextDescription,
          "ValueA"    : valueA,
          "ValueB"    : valueB,
          "MeanA"     : float(numpy.mean(metricAArray)),
          "MeanB"     : float(numpy.mean(metricBArray)),
          "MeanDelta" : float(numpy.mean(deltaArray)),
          "StdDelta"  : float(numpy.std(deltaArray, ddof=1)) if (deltaArray.size > 1) else 0.0,
          "NumSeeds"  : int(deltaArray.size),
          "DeltaArray": deltaArray.tolist(),
        })
  # Return the matched comparison rows of the factor.
  return comparisonRows


# Define the function to bootstrap the confidence interval of the mean effect.
def BootstrapMeanDelta(deltaValues, numSamples, randomSeed, alphaLevel):
  r'''
  Bootstrap the confidence interval of the mean paired delta by resampling runs.
  '''
  # Convert the delta values into a NumPy array.
  deltaArray = numpy.asarray(deltaValues, dtype=numpy.float64)
  # Guard against empty delta arrays.
  if (deltaArray.size == 0):
    # Return a degenerate interval at zero.
    return 0.0, 0.0, 0.0
  # Initialize the bootstrap random generator with the shared seed.
  rng = numpy.random.default_rng(randomSeed)
  # Preallocate the array holding the bootstrap means.
  bootstrapMeans = numpy.full(int(numSamples), numpy.nan, dtype=numpy.float64)
  # Iterate over the requested number of bootstrap resamples.
  for sampleIndex in range(int(numSamples)):
    # Draw the resampled run indexes with replacement.
    resampleIndexes = rng.integers(0, deltaArray.size, size=deltaArray.size)
    # Store the mean of the resampled deltas.
    bootstrapMeans[sampleIndex] = float(numpy.mean(deltaArray[resampleIndexes]))
  # Resolve the confidence bounds of the bootstrap means.
  lowerBound = float(numpy.percentile(bootstrapMeans, 100 * alphaLevel / 2))
  # Resolve the upper confidence bound of the bootstrap means.
  upperBound = float(numpy.percentile(bootstrapMeans, 100 * (1 - alphaLevel / 2)))
  # Return the mean delta and its confidence bounds.
  return float(numpy.mean(deltaArray)), lowerBound, upperBound


# Define the function to plot the forest of the matched comparisons of a factor.
def PlotEffectForest(comparisonRows, factorKey, metricKey, outputDirectory, dpi):
  """
  Render the effect sizes with their confidence intervals as a forest plot.
  """
  # Resolve the number of plotted comparisons.
  numComparisons = len(comparisonRows)
  # Guard against empty forests.
  if (numComparisons == 0):
    # Print the empty-forest disclaimer.
    fprint(f"No matched comparisons for the factor {factorKey}. Skipping its forest plot.")
    # Return without plotting.
    return
  # Define the condensed height of one comparison row in inches.
  rowHeight = 0.26
  # Resolve the total figure height from the rows plus the header and footer margins.
  figureHeight = rowHeight * numComparisons + 1.9
  # Create the forest axis plus a detached annotation axis placed outside of it.
  figure, (axis, annotationAxis) = plt.subplots(
    ncols=2,
    figsize=(11.0, figureHeight),
    gridspec_kw={"width_ratios": [2.6, 1.0], "wspace": 0.03}
  )
  # Resolve the comparison positions on the y-axis.
  positions = numpy.arange(numComparisons)[::-1]
  # Hide the frame and ticks of the annotation axis.
  annotationAxis.set_axis_off()
  # Constrain the annotation axis to a unit horizontal range.
  annotationAxis.set_xlim(0.0, 1.0)
  # Tighten the vertical limits of the forest axis to condense the height.
  axis.set_ylim(-0.75, numComparisons - 0.25)
  # Mirror the forest limits on the annotation axis to keep the rows aligned.
  annotationAxis.set_ylim(axis.get_ylim())
  # Initialize the list for the formatted tick labels.
  tickLabels = []
  # Initialize the ordered set of the matched context factor names.
  contextKeys = []
  # Iterate over every comparison row with its position.
  for position, row in zip(positions, comparisonRows):
    # Split the context string into individual key-value pairs.
    contextParts = [part.strip() for part in str(row["Context"]).split("|") if (part.strip())]
    # Initialize the list of the context values of the current row.
    contextValues = []
    # Iterate over every context key-value pair.
    for part in contextParts:
      # Split the pair into its key and its value.
      key, _, value = part.partition("=")
      # Register the context key once to build the footnote order.
      if (key.strip() not in contextKeys):
        # Append the newly seen context key.
        contextKeys.append(key.strip())
      # Append the context value to the compact label parts.
      contextValues.append(value.strip())
    # Construct the compact tick label with slash-separated context values.
    compactLabel = "{} -> {} / {}".format(row["ValueA"], row["ValueB"], " / ".join(contextValues))
    # Wrap the compact label so that it never dominates the left margin.
    tickLabels.append(textwrap.fill(compactLabel, width=25))
    # Resolve the non-estimable flag of the comparison.
    notEstimable = (not row.get("CIEstimable", True)) or (
        numpy.isnan(float(row["DeltaCILower"])) or numpy.isnan(float(row["DeltaCIUpper"]))
    )
    # Resolve the significance color of the comparison.
    if (notEstimable):
      # Set the color to gray for non-estimable comparisons.
      rowColor = "#7F7F7F"
    elif (row["DeltaCILower"] > 0.0):
      # Set the color to green for significantly positive comparisons.
      rowColor = "#55A868"
    elif (row["DeltaCIUpper"] < 0.0):
      # Set the color to red for significantly negative comparisons.
      rowColor = "#C44E52"
    else:
      # Set the color to blue for non-significant comparisons.
      rowColor = "#4C72B0"
    # Draw the confidence interval whisker of the comparison.
    if (not notEstimable):
      # Draw the whisker only for estimable confidence intervals.
      axis.plot(
        [row["DeltaCILower"], row["DeltaCIUpper"]],
        [position, position],
        color=rowColor,
        lw=1.8,
        alpha=0.9,
        solid_capstyle="round"
      )
    # Draw the mean effect marker of the comparison.
    axis.plot(row["MeanDelta"], position, "o", color=rowColor, markersize=4.5)
    # Attach the effect annotation to the detached right-hand column.
    if (notEstimable):
      # Format the text for non-estimable comparisons.
      annotationText = "{:+.4f} ({} seeds, no CI)".format(row["MeanDelta"], row["NumSeeds"])
    else:
      # Format the text for estimable comparisons.
      annotationText = "{:+.4f} [{:+.4f}, {:+.4f}] ({} seeds)".format(
        row["MeanDelta"],
        row["DeltaCILower"],
        row["DeltaCIUpper"],
        row["NumSeeds"]
      )
    # Place the annotation in the detached right-hand column outside the forest.
    annotationAxis.text(
      0.0,
      position,
      annotationText,
      transform=annotationAxis.get_yaxis_transform(),
      ha="left",
      va="center",
      fontsize=7.0,
      clip_on=False
    )
  # Draw the zero effect reference line.
  axis.axvline(0.0, color="black", linestyle="--", lw=1.1, alpha=0.7)
  # Configure the tick positions.
  axis.set_yticks(positions)
  # Set the compact wrapped labels on the y-axis.
  axis.set_yticklabels(tickLabels, fontsize=7.5)
  # Reduce the tick padding to keep the condensed rows readable.
  axis.tick_params(axis="y", length=0, pad=2)
  # Set the x-axis label.
  axis.set_xlabel("Mean {} delta (B versus A)".format(metricKey), fontsize=9)
  # Set the y-axis label with a dagger referencing the footnote.
  axis.set_ylabel("Matched comparison \u2020", fontsize=9)
  # Compose the title of the forest.
  titleText = (
    "Ablation effect forest - {} (green: significantly positive, "
    "red: significantly negative, gray: no CI - too few shared seeds)"
  ).format(factorKey)
  # Apply text wrapping to the title.
  axis.set_title(textwrap.fill(titleText, width=100), pad=8.0)
  # Add a light grid for readability.
  axis.grid(True, axis="x", linestyle="--", alpha=0.6)
  # Resolve the ordered context description of the footnote.
  contextOrder = " / ".join(contextKeys) if (contextKeys) else "matched factors"
  # Wrap the footnote text so that it stays inside the page width.
  footnoteText = (
    "\u2020 Notation: A -> B / {} ; the trailing values are the matched context "
    "factors held fixed, listed in the order {}.".format(factorKey, contextOrder)
  )
  # Add the wrapped footnote below the forest.
  figure.text(0.4, -0.015, footnoteText, ha="center", va="bottom", fontsize=9)
  # Tighten the layout while reserving space for the footnote.
  figure.tight_layout(rect=[0.0, 0.03, 1.0, 1.0])
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "AblationForest_{}".format(factorKey)),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Ablation forest of {} saved to {}".format(factorKey, outputDirectory))


# Define the function to plot the pooled means of every factor value.
def PlotFactorValueMeans(factorSummaries, metricKey, outputDirectory, dpi):
  r'''
  Render the pooled mean metric of every factor value with its error bars.
  '''
  # Resolve the studied factor keys.
  factorKeys = list(factorSummaries.keys())
  # Guard against empty factor summaries.
  if (not factorKeys):
    # Print the empty-summaries disclaimer.
    fprint("No factor value summaries were collected. Skipping the factor value plot.")
    # Return without plotting.
    return
  # Create one subplot per studied factor.
  figure, axes = plt.subplots(1, len(factorKeys), figsize=(4.2 * len(factorKeys), 5.0))
  # Normalize the axes into an iterable of single axes.
  axesIterable = numpy.atleast_1d(axes)
  # Iterate over every factor key with its subplot.
  for axis, factorKey in zip(axesIterable, factorKeys):
    # Resolve the factor value summaries of the factor.
    valueRows = factorSummaries[factorKey]
    # Resolve the bar positions of the factor values.
    positions = numpy.arange(len(valueRows))
    # Draw the pooled means with their standard-deviation whiskers.
    axis.bar(positions, [row["MetricMean"] for row in valueRows],
             yerr=[row["MetricStd"] for row in valueRows], capsize=4, color="#4C72B0", alpha=0.85)
    # Configure the tick positions and labels.
    axis.set_xticks(positions)
    # Assign the real factor value tick labels.
    axis.set_xticklabels([str(row["Value"]) for row in valueRows], rotation=30, ha="right")
    # Set the axis labels and title.
    axis.set_xlabel(factorKey)
    axis.set_ylabel("Pooled mean {}".format(metricKey))
    axis.set_title("{} ({} runs)".format(factorKey, sum(row["NumRecords"] for row in valueRows)))
    # Add a light grid for readability.
    axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout.
  figure.tight_layout()
  # Save the figure through the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputDirectory), "FactorValueMeans"),
    fig=figure,
    dpi=dpi,
    show=False,
    exportPdf=True,
    exportPng=True,
  )
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message.
  fprint("Factor value means figure saved to " + str(outputDirectory))


# Define the main execution block.
if (__name__ == "__main__"):
  # Print a message indicating the start of the script.
  fprint("Starting the ablation effect decomposition script.")
  # Ignore warnings to keep the console output clean.
  IgnoreWarnings()
  # Update Matplotlib settings for better visualization.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="Ablation Effect Decomposition")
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

  # Extract the target split used for the ablation analysis.
  splitName = config.get("TargetSplit", "test")
  # Print the target split being used.
  fprint(f"Using split \"{splitName}\" for the ablation analysis.")

  # Define the metric key to analyze.
  metricKey = config.get("StatMetric", "Weighted F1")
  # Print the metric being used for the ablation analysis.
  fprint("Using metric for the ablation analysis:", metricKey)

  # Extract the ablation effect configuration section.
  ablationConfig = config.get("AblationEffect", {})
  # Read the studied factor keys of the ablation grid.
  factorKeys = [str(factorKey) for factorKey in ablationConfig.get(
    "Factors", ["ModelName", "OptimizerName", "BatchSize", "LossFunction"])]
  # Print the studied factors.
  fprint("Studied factors:", factorKeys)
  # Read the number of bootstrap resamples of the mean effects.
  numBootstrap = int(ablationConfig.get("BootstrapSamples", 1000))
  # Read the shared bootstrap random seed.
  bootstrapSeed = int(ablationConfig.get("BootstrapSeed", 42))
  # Read the significance level used for the confidence intervals.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the minimum number of shared seed runs required for a confidence interval.
  minSeedsForCI = int(ablationConfig.get("MinSeedsForCI", 2))
  # Print the minimum shared-seed requirement of the confidence intervals.
  fprint("Confidence intervals require at least {} shared seed run(s) per comparison.".format(minSeedsForCI))
  # Read the figure resolution of the exported figures.
  figureDpi = int(ablationConfig.get("Dpi", 720))

  # Define the path to the raw results CSV file.
  csvRawPath = Path(baseOutputDir) / "RawResults.csv"
  # Check if the raw results CSV file exists.
  if (not csvRawPath.exists()):
    # Raise an error if the file is not found.
    raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Run the main pipeline and Phase2B first.")
  # Read the raw results CSV file.
  records = pd.read_csv(csvRawPath)
  # Filter the records for the specified split.
  splitRecords = records[records["SplitName"] == splitName.lower().capitalize()].copy()
  # Check if any records were found for the split.
  if (splitRecords.empty):
    # Raise an error if no records are found.
    raise ValueError(f"No records found for split \"{splitName}\" in `RawResults.csv`.")
  # Check that the configured metric exists in the records.
  if (metricKey not in splitRecords.columns):
    # Raise an error when the metric column is missing.
    raise ValueError(f"Metric \"{metricKey}\" not found in `RawResults.csv` columns: {splitRecords.columns.tolist()}")
  # Validate the configured factor keys against the records.
  missingFactors = [factorKey for factorKey in factorKeys if (factorKey not in splitRecords.columns)]
  # Raise an error when factor columns are missing.
  if (missingFactors):
    # Raise the informative validation error.
    raise ValueError(f"Factor columns {missingFactors} not found in `RawResults.csv` columns: "
                     f"{splitRecords.columns.tolist()}")
  # Print the number of analyzed records.
  fprint(f"Analyzing {len(splitRecords)} record(s) across "
         f"{splitRecords['ExperimentName'].nunique()} experiment(s).")

  # Define the output directory for the ablation analysis results.
  outputDirectory = Path(baseOutputDir) / "AblationEffectAnalysis"
  # Create the output directory if it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)

  # Initialize the list holding the matched comparison rows of all factors.
  allComparisonRows = []
  # Initialize the dictionary holding the per-factor value summaries.
  factorSummaries = {}
  # Initialize the counter of the comparisons without an estimable interval.
  numNotEstimable = 0
  # Iterate over every studied factor key.
  for factorKey in factorKeys:
    # Print the factor being analyzed.
    fprint(f"Analyzing the factor: {factorKey}")
    # Resolve the remaining factor keys defining the matched contexts.
    otherFactorKeys = [otherKey for otherKey in factorKeys if (otherKey != factorKey)]
    # Collect the matched comparisons of the current factor.
    comparisonRows = CollectMatchedComparisons(splitRecords, factorKey, metricKey, otherFactorKeys)
    # Iterate over every matched comparison of the factor.
    for row in comparisonRows:
      # Stamp whether the comparison carries enough shared seeds for a CI.
      row["CIEstimable"] = bool(row["NumSeeds"] >= minSeedsForCI)
      # Bootstrap the confidence interval of the estimable comparisons only.
      if (row["CIEstimable"]):
        # Bootstrap the confidence interval of the mean effect.
        meanDelta, deltaLower, deltaUpper = BootstrapMeanDelta(
          row.pop("DeltaArray"), numBootstrap, bootstrapSeed, alphaLevel)
        # Stamp the bootstrap statistics onto the comparison row.
        row["DeltaCILower"] = deltaLower
        # Stamp the bootstrap statistics onto the comparison row.
        row["DeltaCIUpper"] = deltaUpper
        # Stamp the significance flag of the comparison.
        row["Significant"] = bool((deltaLower > 0.0) or (deltaUpper < 0.0))
        # Print the matched comparison summary.
        fprint("  {} -> {} under [{}]: mean delta={:+.6f}, {:.1f}% CI=[{:+.6f}, {:+.6f}]{}.".format(
          row["ValueA"], row["ValueB"], row["Context"], row["MeanDelta"], 100 * (1 - alphaLevel),
          deltaLower, deltaUpper, " *" if (row["Significant"]) else ""))
      else:
        # Drop the delta array of the non-estimable comparison.
        row.pop("DeltaArray")
        # Stamp the non-estimable sentinel bounds of the comparison.
        row["DeltaCILower"] = float("nan")
        # Stamp the non-estimable sentinel bounds of the comparison.
        row["DeltaCIUpper"] = float("nan")
        # Stamp the significance flag of the non-estimable comparison.
        row["Significant"] = False
        # Count the comparison without an estimable interval.
        numNotEstimable += 1
        # Print the matched comparison summary without a fake interval.
        fprint("  {} -> {} under [{}]: mean delta={:+.6f} (n={}; CI not estimable - fewer than {} shared "
               "seed runs).".format(
          row["ValueA"], row["ValueB"], row["Context"], row["MeanDelta"], row["NumSeeds"], minSeedsForCI))
    # Extend the global comparison rows of the phase.
    allComparisonRows.extend(comparisonRows)
    # Plot the forest of the matched comparisons of the factor.
    PlotEffectForest(comparisonRows, factorKey, metricKey, outputDirectory, figureDpi)
    # Collect the value summaries of the factor across all records.
    valueSummaries = []
    # Iterate over every distinct factor value of the records.
    for factorValue in sorted(splitRecords[factorKey].dropna().astype(str).unique().tolist()):
      # Filter the records of the current factor value.
      valueRecords = splitRecords[splitRecords[factorKey].astype(str) == factorValue]
      # Resolve the metric values of the factor value.
      metricValues = pandas.to_numeric(valueRecords[metricKey], errors="coerce").dropna().to_numpy()
      # Append the pooled summary of the factor value.
      valueSummaries.append({
        "Factor"    : factorKey,
        "Value"     : str(factorValue),
        "NumRecords": int(metricValues.size),
        "MetricMean": float(numpy.mean(metricValues)) if (metricValues.size > 0) else float("nan"),
        "MetricStd" : float(numpy.std(metricValues, ddof=1)) if (metricValues.size > 1) else 0.0,
      })
    # Store the value summaries of the factor.
    factorSummaries[factorKey] = valueSummaries

  # Raise an informative error when no matched comparison was found at all.
  if (not allComparisonRows):
    # Raise the empty-study failure.
    raise RuntimeError(
      "No matched factor pair was found in `RawResults.csv`. The ablation decomposition requires at "
      "least two records sharing an identical context that differ in exactly one factor.")
  # Print the number of matched comparisons.
  fprint("Collected {} matched comparison(s) across {} factor(s).".format(
    len(allComparisonRows), len(factorKeys)))
  # Print the number of comparisons without an estimable interval.
  if (numNotEstimable > 0):
    # Report the non-estimable comparisons explicitly.
    fprint("{} comparison(s) carry fewer than {} shared seed run(s) and are reported without a "
           "confidence interval.".format(numNotEstimable, minSeedsForCI))

  # Convert the comparison rows into a DataFrame.
  comparisonFrame = pandas.DataFrame(allComparisonRows)
  # Reorder the comparison columns with the factor first.
  comparisonFrame = comparisonFrame[["Factor", "Context", "ValueA", "ValueB", "MeanA", "MeanB",
                                     "MeanDelta", "StdDelta", "CIEstimable", "DeltaCILower", "DeltaCIUpper",
                                     "NumSeeds", "Significant"]]
  # Export the matched comparison table.
  comparisonFrame.to_csv(outputDirectory / "AblationComparisons.csv", index=False)
  # Flatten the factor value summaries into a table.
  valueSummaryFrame = pandas.DataFrame(
    [row for valueRows in factorSummaries.values() for row in valueRows])
  # Export the per-factor value summary table.
  valueSummaryFrame.to_csv(outputDirectory / "FactorValueSummary.csv", index=False)
  # Plot the pooled means of every factor value.
  PlotFactorValueMeans(factorSummaries, metricKey, outputDirectory, figureDpi)

  # Resolve the number of significant comparisons.
  numSignificant = int(comparisonFrame["Significant"].sum())
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "TargetSplit"     : splitName,
    "Objective"       : metricKey,
    "Factors"         : factorKeys,
    "BootstrapSamples": numBootstrap,
    "BootstrapSeed"   : bootstrapSeed,
    "Alpha"           : alphaLevel,
    "MinSeedsForCI"   : minSeedsForCI,
    "NumComparisons"  : len(allComparisonRows),
    "NumSignificant"  : numSignificant,
    "NumNotEstimable" : int(numNotEstimable),
    "Comparisons"     : comparisonFrame.to_dict(orient="records"),
    "FactorValues"    : valueSummaryFrame.to_dict(orient="records"),
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "AblationEffectSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=2)
  # Print the aggregated summary.
  fprint("Ablation effect decomposition complete: {} comparison(s), {} significant at the {:.1f}% level "
         "({} without an estimable CI). Results saved to {}".format(
    len(allComparisonRows), numSignificant, 100 * (1 - alphaLevel), int(numNotEstimable),
    outputDirectory))
