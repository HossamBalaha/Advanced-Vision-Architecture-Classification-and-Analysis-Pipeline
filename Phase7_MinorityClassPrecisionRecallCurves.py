import argparse
import ast
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
import pandas
import pandas as pd
from HMB.Initializations import IgnoreWarnings
from HMB.Initializations import UpdateMatplotlibSettings
from HMB.PerformanceMetrics import CalculatePerformanceMetrics
from HMB.PlotsHelper import SaveMatplotlibFigure
from HMB.Utils import ReadProjectConfig
from HMB.Utils import fprint
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

from Phase1_PyTorchPretrainedViTPipeline import PyTorchFolderBasedDataPipeline


def LoadPredictionsFromCsv(csvPath):
  # Read the CSV file into a pandas DataFrame.
  dataFrame = pandas.read_csv(csvPath)

  # Initialize lists to store actual labels and predicted probabilities.
  actualLabels = []

  # Initialize the list for predicted probabilities.
  predictedProbs = []

  # Iterate over each row in the DataFrame.
  for index, row in dataFrame.iterrows():
    # Append the actual label to the list.
    actualLabels.append(int(row["Actual"]))

    # Parse the string representation of the probability list.
    probList = ast.literal_eval(row["PredProb"])

    # Append the parsed probability list.
    predictedProbs.append(probList)

  # Convert the lists to numpy arrays.
  actualLabelsNp = numpy.array(actualLabels)

  # Convert probabilities to a 2D numpy array.
  predictedProbsNp = numpy.array(predictedProbs)

  # Return the actual labels and predicted probabilities.
  return actualLabelsNp, predictedProbsNp


def IdentifyMinorityClasses(actualLabels, minorityRatio=0.33):
  # Get unique labels and their counts.
  uniqueLabels, classCounts = numpy.unique(actualLabels, return_counts=True)

  # Calculate the threshold for minority classes.
  threshold = numpy.percentile(classCounts, minorityRatio * 100)

  # Identify classes with counts less than or equal to the threshold.
  minorityClasses = uniqueLabels[classCounts <= threshold]

  # Return the array of minority class indices.
  return minorityClasses


def PlotPrecisionRecallCurves(actualLabels, predictedProbs, classNames, outputDirectory, minorityClasses):
  # Convert the output directory to a Path object.
  outputPath = Path(outputDirectory)

  # Create the output directory if it does not exist.
  outputPath.mkdir(parents=True, exist_ok=True)

  # Create a matplotlib figure for the PRC plot.
  fig, ax = plt.subplots(figsize=(8, 6))

  # Get the number of classes.
  numClasses = predictedProbs.shape[1]

  # Generate a list of colors for the classes.
  colors = plt.cm.tab20(numpy.linspace(0, 1, max(numClasses, 20)))

  # Iterate over each class to compute and plot the PRC.
  for classIdx in range(numClasses):
    # Create a binary indicator for the current class.
    binaryLabels = (actualLabels == classIdx).astype(int)

    # Extract the predicted probabilities for the current class.
    classProbs = predictedProbs[:, classIdx]

    # Compute the precision-recall curve.
    precision, recall, _ = precision_recall_curve(binaryLabels, classProbs)

    # Compute the average precision score (AUPRC).
    auprc = average_precision_score(binaryLabels, classProbs)

    # Get the class name from the mapping.
    className = classNames.get(classIdx, "Class_" + str(classIdx))

    # Determine if the current class is a minority class.
    isMinority = classIdx in minorityClasses

    # Set line width based on minority status.
    lineWidth = 3.0 if (isMinority) else 1.0

    # Set alpha for non-minority classes to fade them slightly.
    lineAlpha = 1.0 if (isMinority) else 0.5

    # Set marker style for minority classes.
    markerStyle = "o" if (isMinority) else ""

    # Set markevery to avoid overcrowding markers.
    markEvery = 20 if (isMinority) else 0

    # Plot the precision-recall curve.
    ax.plot(
      recall,
      precision,
      lw=lineWidth,
      alpha=lineAlpha,
      color=colors[classIdx],
      marker=markerStyle,
      markersize=4,
      markevery=markEvery,
      label=className + " (AUPRC = " + str(round(auprc, 3)) + ")"
    )

  # Set the x-axis label.
  ax.set_xlabel("Recall", fontweight="bold")

  # Set the y-axis label.
  ax.set_ylabel("Precision", fontweight="bold")

  # Set the title of the plot.
  ax.set_title("Precision-Recall Curves (Minority Classes Highlighted)", fontsize=16, fontweight="bold")

  # Add a grid for better readability.
  ax.grid(True, linestyle="--", alpha=0.6)

  # Set the x-axis limits.
  ax.set_xlim([0.0, 1.05])

  # Set the y-axis limits.
  ax.set_ylim([0.0, 1.05])

  # Add the legend to the plot.
  ax.legend(loc="lower left", fontsize=9, title="Classes", title_fontsize=11)

  # Adjust the layout to prevent clipping.
  fig.tight_layout()

  # Define the base file name for saving.
  baseFileName = "PrecisionRecallCurves"

  # Save the figure as both high-resolution PNG and vector PDF using the HMB helper.
  SaveMatplotlibFigure(
    os.path.join(str(outputPath), baseFileName),
    fig=fig,
    dpi=300,
    show=False,
    exportPdf=True,
    exportPng=True
  )

  # Close the figure to free memory.
  plt.close(fig)

  # Print confirmation message for the saved plots.
  fprint("Precision-Recall Curves saved to " + str(outputPath))


if (__name__ == "__main__"):
  fprint("Starting the Minority Class Precision-Recall Curve analysis script.")
  IgnoreWarnings()
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="ViT Pipeline Minority Class Precision-Recall Curve Analysis")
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
  fprint("Getting the results from:", baseOutputDir)

  # Extract the data dir from the configs.
  datasetPath = config.get("DataDir", "./data")
  fprint("Dataset path:", datasetPath)

  # Extract the split name from the configuration.
  splitName = config.get("TargetSplit", "test")
  fprint(f"Using split \"{splitName}\".")

  # Find the best model checkpoint path from the configuration or use a specific checkpoint if provided.
  specificCheckpointPath = config.get("SpecificCheckpointPath", None)
  if (specificCheckpointPath is not None):
    modelCheckpointPath = specificCheckpointPath
  else:
    # If no specific checkpoint is provided, use the best checkpoint from the RawResults csv file.
    csvRawPath = Path(baseOutputDir) / "RawResults.csv"
    if (not csvRawPath.exists()):
      raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Cannot determine best model checkpoint.")
    records = pd.read_csv(csvRawPath)
    # Filter records for the specified split and find the best model based on validation accuracy.
    splitRecords = records[records["SplitName"] == splitName.lower().capitalize()]
    if (splitRecords.empty):
      raise ValueError(f"No records found for split \"{splitName}\" in `RawResults.csv`.")
    bestRecordIdx = splitRecords.loc[splitRecords["Weighted Accuracy"].idxmax()]
    modelCheckpointPath = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx[
      "RunName"] / "FinalModel.pt"
    if (not Path(modelCheckpointPath).exists()):
      raise FileNotFoundError(f"Best model checkpoint not found at {modelCheckpointPath}. Please check the path.")
  fprint(f"Using model checkpoint: {modelCheckpointPath}.")

  # Define the output directory for the results based on the best model's experiment and run names.
  outputDirectory = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx[
    "RunName"] / "PRC_Analysis"
  modelName = bestRecordIdx["ExperimentName"].split("-")[1]
  fprint(f"Detected model name: {modelName}.")

  # Determine effective image size based on model.
  imageSize = int(config.get("ImageSize", 224))
  effectiveImageSize = imageSize
  if (modelName == "SwinTransformerV2"):
    effectiveImageSize = 256
    fprint(f"Detected SwinTransformerV2. Overriding image size to {effectiveImageSize}.")

  # Create the data pipeline to get the dataloaders and class names.
  dataPipeline = PyTorchFolderBasedDataPipeline(dataDir=datasetPath, imageSize=effectiveImageSize)
  numClasses = len(dataPipeline.classNames)
  classNamesMapping = {idx: name for idx, name in enumerate(dataPipeline.classNames)}
  fprint(f"Detected {numClasses} classes: {classNamesMapping}")

  # Define the path to the detailed predictions CSV file.
  csvPath = Path(baseOutputDir) / bestRecordIdx["ExperimentName"] / bestRecordIdx[
    "RunName"] / splitName.lower().capitalize() / f"{splitName.lower().capitalize()}DetailedPredictions.csv"
  if (not csvPath.exists()):
    raise FileNotFoundError(f"`DetailedPredictions.csv` not found at {csvPath}. Cannot perform PRC analysis.")
  fprint(f"Loading predictions from: {csvPath}")

  # Load the predictions from the CSV file.
  actualLabels, predictedProbs = LoadPredictionsFromCsv(csvPath)

  # Identify the minority classes in the test set.
  minorityClasses = IdentifyMinorityClasses(actualLabels, minorityRatio=0.33)

  # Generate hard predictions for overall metrics calculation.
  hardPredictions = numpy.argmax(predictedProbs, axis=1)

  # Calculate the confusion matrix for overall performance metrics.
  confMatrix = confusion_matrix(actualLabels, hardPredictions)

  # Calculate comprehensive performance metrics using the HMB helper.
  overallMetrics = CalculatePerformanceMetrics(confMatrix, addWeightedAverage=True)

  # Print the overall weighted F1 score to the console.
  fprint("Overall Weighted F1 Score: " + str(round(overallMetrics["Weighted F1"], 4)))

  # Print the overall Macro F1 score to the console.
  fprint("Overall Macro F1 Score: " + str(round(overallMetrics["Macro F1"], 4)))

  # Plot the Precision-Recall Curves with minority class highlighting.
  PlotPrecisionRecallCurves(actualLabels, predictedProbs, classNamesMapping, outputDirectory, minorityClasses)

  # Print the completion message.
  fprint("Precision-Recall Curve analysis complete.")
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  dataPipeline.Shutdown()
