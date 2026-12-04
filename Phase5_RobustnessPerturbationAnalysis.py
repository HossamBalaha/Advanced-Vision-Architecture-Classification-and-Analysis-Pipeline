# ==============================================================================
# PHASE 5 (ALTERNATIVE) - ROBUSTNESS AND PERTURBATION ANALYSIS.
# ==============================================================================
# This is the alternative implementation of Phase5_RobustnessPerturbationAnalysis.
# It keeps the exact HMB evaluation engine and model-resolution logic.
# It adds configuration-driven evaluation, stratified sampling, and auditability.

# Import the argument parsing module.
import argparse
# Import the JSON module for serialization.
import json
# Import the NumPy library for numerical operations.
import numpy
# Import the Pandas library for data manipulation.
import pandas as pd
# Import the PyTorch library for deep learning operations.
import torch
# Import the warning and matplotlib initialization utilities.
from HMB.Initializations import IgnoreWarnings, UpdateMatplotlibSettings
# Import the model building utility.
from HMB.PyTorchClassificationModelsZoo import BuildViTModel
# Import the model loading and evaluation utilities.
from HMB.PyTorchHelper import LoadModel, EvaluateModelOnPerturbations
# Import the utility functions for printing and configuration reading.
from HMB.Utils import fprint, NumpyEncoder, ReadProjectConfig
# Import the Image class from PIL.
from PIL import Image
# Import the Path class for filesystem operations.
from pathlib import Path
# Import the torchvision transforms module.
from torchvision import transforms

# Import the data pipeline from Phase 1.
from Phase1_PyTorchPretrainedViTPipeline import PyTorchFolderBasedDataPipeline


# Define the function to create a prediction callable for the HMB evaluator.
def CreatePredictionCallable(model, device, imageSize):
  # Define the image transformation pipeline.
  transformPipeline = transforms.Compose([
    # Resize the image to the target size.
    transforms.Resize((imageSize, imageSize)),
    # Convert the image to a tensor.
    transforms.ToTensor()
  ])

  # Define the prediction function that accepts an image and optional extra arguments.
  def PredictFn(*args):
    # Extract the image argument from the first positional argument.
    imageInput = args[0]

    # Convert the input to a PIL Image regardless of the original type.
    if (isinstance(imageInput, torch.Tensor)):
      # Squeeze batch dimension if present and convert to PIL.
      tensorInput = imageInput.squeeze(0) if (imageInput.dim() == 4) else imageInput
      # Convert the tensor to a PIL Image.
      pilImage = transforms.ToPILImage()(tensorInput.cpu())
    elif (isinstance(imageInput, numpy.ndarray)):
      # Check if the numpy array is in CHW format and convert to HWC.
      if (imageInput.ndim == 3 and imageInput.shape[0] <= 4):
        # Transpose from CHW to HWC format.
        imageInput = numpy.transpose(imageInput, (1, 2, 0))
      # Check if the array is float and scale to uint8.
      if (imageInput.dtype == numpy.float32 or imageInput.dtype == numpy.float64):
        # Scale float values to the zero to two hundred fifty-five range.
        imageInput = (imageInput * 255.0).clip(0, 255).astype(numpy.uint8)
      # Check if the image has an alpha channel and remove it.
      if (imageInput.ndim == 3 and imageInput.shape[2] == 4):
        # Drop the alpha channel to keep only RGB.
        imageInput = imageInput[:, :, :3]
      # Check if the image is grayscale and convert to RGB.
      if (imageInput.ndim == 2):
        # Stack grayscale into three channels.
        imageInput = numpy.stack([imageInput, imageInput, imageInput], axis=-1)
      # Convert the numpy array to a PIL Image.
      pilImage = Image.fromarray(imageInput)
    elif (isinstance(imageInput, Image.Image)):
      # Use the PIL Image directly.
      pilImage = imageInput
    else:
      # Raise an error for unsupported input types.
      raise TypeError("Unsupported input type: " + str(type(imageInput)))

    # Ensure the PIL Image is in RGB mode.
    if (pilImage.mode != "RGB"):
      # Convert to RGB mode.
      pilImage = pilImage.convert("RGB")

    # Apply the transformation pipeline and add a batch dimension.
    inputTensor = transformPipeline(pilImage).unsqueeze(0).to(device)

    # Disable gradient computation for inference.
    with torch.no_grad():
      # Perform the forward pass through the model.
      outputs = model(inputTensor)
      # Check if the output is a tuple and extract the logits.
      if (isinstance(outputs, tuple)):
        # Extract the first element as logits.
        outputs = outputs[0]
      # Apply softmax to get probabilities and move to CPU.
      probabilities = torch.softmax(outputs, dim=1).cpu().numpy()

    # Return the one-dimensional array of class probabilities for the first sample.
    return probabilities[0]

  # Return the prediction function.
  return PredictFn


# Define the function to persist the robustness run configuration echo.
def WriteRobustnessRunConfig(outputPath, runConfig):
  # Persist the resolved run configuration as a JSON artifact.
  with open(Path(outputPath) / "RobustnessRunConfig.json", "w") as jsonFile:
    # Dump the run configuration with indentation and the NumPy-aware encoder.
    jsonFile.write(json.dumps(runConfig, indent=4, cls=NumpyEncoder))
  # Print the persistence confirmation.
  fprint("Robustness run configuration saved to " + str(Path(outputPath) / "RobustnessRunConfig.json"))


# Define the function to persist the returned robustness results dictionary.
def WriteRobustnessResults(outputPath, robustnessResults):
  # Guard the persistence against non-serializable HMB return payloads.
  try:
    # Persist the returned robustness results as a JSON artifact.
    with open(Path(outputPath) / "RobustnessResults.json", "w") as jsonFile:
      # Dump the results dictionary with indentation and the NumPy-aware encoder.
      jsonFile.write(json.dumps(robustnessResults, indent=4, cls=NumpyEncoder))
    # Print the persistence confirmation.
    fprint("Robustness results dictionary saved to " + str(Path(outputPath) / "RobustnessResults.json"))
  except (TypeError, ValueError):
    # Fall back to a plain text representation for exotic payloads.
    with open(Path(outputPath) / "RobustnessResults.txt", "w") as textFile:
      # Write the raw string representation of the results.
      textFile.write(str(robustnessResults))
    # Print the fallback persistence confirmation.
    fprint("Robustness results dictionary saved to " + str(Path(outputPath) / "RobustnessResults.txt"))


# Define the function to print a defensive summary of the robustness results.
def PrintRobustnessSummary(robustnessResults):
  # Check whether the HMB helper returned a dictionary summary.
  if (isinstance(robustnessResults, dict)):
    # Print the summary banner.
    fprint("Robustness summary keys: " + ", ".join(str(key) for key in robustnessResults.keys()))
    # Iterate over the top-level entries of the results dictionary.
    for (key, value) in robustnessResults.items():
      # Print only scalar entries to keep the console summary readable.
      if (isinstance(value, (int, float, str, bool)) or (value is None)):
        # Print the scalar summary line.
        fprint("  " + str(key) + ": " + str(value))
  else:
    # Print the plain type of the returned payload when it is not a dictionary.
    fprint("Robustness results returned as: " + type(robustnessResults).__name__)


# Define the function to stage a stratified random subset of a dataset split.
def StageStratifiedSubset(datasetDirectory, subsetName, maxSamples, seed, stagingRoot):
  # Resolve the split directory of the source dataset.
  splitDir = Path(datasetDirectory) / subsetName
  # Raise an explicit error when the split directory is missing.
  if (not splitDir.is_dir()):
    # Raise the discovery error.
    raise FileNotFoundError("Split directory not found: " + str(splitDir))
  # Collect the class directories in sorted order.
  classDirs = sorted([entry for entry in splitDir.iterdir() if (entry.is_dir())])
  # Raise an explicit error when no class directories exist.
  if (not classDirs):
    # Raise the discovery error.
    raise FileNotFoundError("No class directories found under: " + str(splitDir))
  # Compute the per-class quota of the balanced draw.
  perClass = max(1, maxSamples // len(classDirs))
  # Initialize the seeded random generator.
  generator = numpy.random.default_rng(seed)
  # Initialize the staged selection records.
  selectionRecords = []
  # Iterate over the class directories.
  for classDir in classDirs:
    # Collect the image files of the class in sorted order for a stable draw.
    imageFiles = sorted([
      path for path in classDir.iterdir()
      if (path.is_file() and (path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}))
    ])
    # Draw the quota without replacement when the class exceeds it.
    if (len(imageFiles) > perClass):
      # Draw the seeded random indices without replacement.
      chosenIndices = sorted(generator.choice(len(imageFiles), size=perClass, replace=False).tolist())
      # Resolve the chosen file paths.
      chosen = [imageFiles[index] for index in chosenIndices]
    else:
      # Keep every file when the class fits the quota.
      chosen = list(imageFiles)
    # Record the staged files of the class.
    selectionRecords.extend([
      {"Class": classDir.name, "SourcePath": str(path)} for path in chosen
    ])
  # Define the staged dataset root directory.
  stagedRoot = Path(stagingRoot)
  # Create the staged split directory structure.
  stagedSplitDir = stagedRoot / subsetName
  # Create the staged split directory when missing.
  stagedSplitDir.mkdir(parents=True, exist_ok=True)
  # Stage every selected file into the mirrored class directories.
  for record in selectionRecords:
    # Resolve the staged class directory.
    stagedClassDir = stagedSplitDir / record["Class"]
    # Create the staged class directory when missing.
    stagedClassDir.mkdir(parents=True, exist_ok=True)
    # Resolve the staged file path.
    stagedPath = stagedClassDir / Path(record["SourcePath"]).name
    # Link or copy the source file into the staged tree.
    if (not stagedPath.exists()):
      # Try a space-efficient symlink first.
      try:
        # Create a relative symlink to the source file.
        stagedPath.symlink_to(Path(record["SourcePath"]))
      except (OSError, NotImplementedError):
        # Fall back to a plain copy when symlinks are unavailable.
        import shutil
        # Copy the source file into the staged tree.
        shutil.copyfile(record["SourcePath"], stagedPath)
  # Persist the staged selection manifest for full auditability.
  manifestPath = stagedRoot / "StratifiedSubsetManifest.json"
  # Write the manifest next to the staged tree.
  with open(manifestPath, "w") as manifestFile:
    # Dump the selection records and the staging parameters.
    manifestFile.write(json.dumps({
      "Seed"      : seed,
      "Subset"    : subsetName,
      "MaxSamples": maxSamples,
      "PerClass"  : perClass,
      "Selection" : selectionRecords,
    }, indent=4))
  # Print the staging confirmation.
  fprint("Staged stratified subset of {} files (seed {}, {} per class) at {}.".format(
    len(selectionRecords), seed, perClass, stagedSplitDir))
  # Return the staged dataset root directory.
  return stagedRoot


# Define the function to run robustness analysis.
def RunRobustnessAnalysis(model, datasetDirectory, outputDirectory, imageSize, classNames, device,
                          perturbationsList=None, severityLevels=None, maxSamples=200, subsetName="test",
                          figureDpi=720, samplingMode="enumerated", samplingSeed=42):
  # Resolve the perturbation families with the previous default behavior.
  perturbationsList = list(perturbationsList) if (perturbationsList) else ["gaussian", "brightness", "jpeg", "speckle",
                                                                           "contrast"]
  # Resolve the severity levels with the previous default behavior.
  severityLevels = list(severityLevels) if (severityLevels) else [0.1, 0.2, 0.3, 0.4, 0.5]
  # Convert the output directory to a Path object.
  outputPath = Path(outputDirectory)
  # Create the output directory if it does not exist.
  outputPath.mkdir(parents=True, exist_ok=True)
  # Stage a seeded stratified random subset when the sampling mode requests it.
  effectiveDatasetDir = datasetDirectory
  if (samplingMode == "stratified"):
    # Stage the stratified subset next to the robustness artifacts.
    effectiveDatasetDir = StageStratifiedSubset(
      datasetDirectory=datasetDirectory,
      subsetName=subsetName,
      maxSamples=maxSamples,
      seed=samplingSeed,
      stagingRoot=outputPath / "StratifiedSubset",
    )
  # Print the starting message.
  fprint("Starting robustness and perturbation analysis.")
  # Print the resolved evaluation grid for full run provenance.
  fprint(
    "Robustness grid: {} perturbation(s) x {} severity level(s) (max {} samples, split \"{}\", dpi {}, sampling \"{}\", seed {}).".format(
      len(perturbationsList), len(severityLevels), maxSamples, subsetName, figureDpi, samplingMode, samplingSeed))
  # Create the prediction callable for the HMB evaluator.
  predictFn = CreatePredictionCallable(model, device, imageSize)
  # Call the HMB helper to evaluate the model on perturbations.
  robustnessResults = EvaluateModelOnPerturbations(
    model=predictFn,
    run="RobustnessRun",
    datasetDir=str(effectiveDatasetDir),
    storeDir=str(outputPath),
    perturbations=perturbationsList,
    levels=severityLevels,
    maxSamples=maxSamples,
    preprocessFn=None,
    subset=subsetName,
    eps=1e-10,
    dpi=figureDpi,
  )
  # Persist the resolved run configuration next to the HMB artifacts.
  WriteRobustnessRunConfig(outputPath, {
    "Perturbations" : perturbationsList,
    "SeverityLevels": severityLevels,
    "MaxSamples"    : maxSamples,
    "Subset"        : subsetName,
    "Dpi"           : figureDpi,
    "ImageSize"     : imageSize,
    "SamplingMode"  : samplingMode,
    "SamplingSeed"  : samplingSeed,
  })
  # Persist the returned robustness results dictionary next to the HMB artifacts.
  WriteRobustnessResults(outputPath, robustnessResults)
  # Print the defensive console summary of the returned results.
  PrintRobustnessSummary(robustnessResults)
  # Print the completion message.
  fprint("Robustness analysis complete. Results saved to " + str(outputPath))
  # Return the results dictionary.
  return robustnessResults


if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the robustness and perturbation analysis script.")
  # Ignore warnings and update the matplotlib settings for headless rendering.
  IgnoreWarnings()
  # Update the matplotlib settings for headless rendering.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="Robustness and Perturbation Analysis")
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
  # Print the base output directory.
  fprint("Getting the results from: " + baseOutputDir)

  # Extract the data directory from the configs.
  datasetPath = config.get("DataDir", "./data")
  # Print the dataset path.
  fprint("Dataset path: " + datasetPath)

  # Resolve the optional Robustness section of the configuration.
  robustnessConfig = config.get("Robustness", {})
  # Resolve the perturbation families defaulting to the previous behavior.
  perturbationsList = [str(name) for name in robustnessConfig.get(
    "Perturbations", ["gaussian", "brightness", "jpeg", "speckle", "contrast"])]
  # Resolve the severity levels defaulting to the previous behavior.
  severityLevels = [float(level) for level in robustnessConfig.get(
    "SeverityLevels", [0.1, 0.2, 0.3, 0.4, 0.5])]
  # Resolve the maximum number of evaluated samples per perturbation.
  maxSamples = int(robustnessConfig.get("MaxSamples", 200))
  # Resolve the evaluated split defaulting to the TargetSplit key then test.
  subsetName = str(robustnessConfig.get("Subset", config.get("TargetSplit", "test")))
  # Resolve the figure resolution of the robustness figures.
  figureDpi = int(robustnessConfig.get("Dpi", 720))
  # Resolve the subset sampling mode enumerated keeps previous behavior stratified draws random subset.
  samplingMode = str(robustnessConfig.get("SamplingMode", "enumerated"))
  # Resolve the seed of the stratified random draw.
  samplingSeed = int(robustnessConfig.get("SamplingSeed", 42))

  # Extract the device preference from the configuration.
  devicePref = config.get("Device", "auto")
  # Determine the computation device.
  if (devicePref == "auto"):
    # Use CUDA if available otherwise CPU.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the specified device.
    device = devicePref
  # Print the selected computation device.
  fprint("Using device: " + device + ".")

  # Extract the split name from the configuration.
  splitName = config.get("TargetSplit", "test")
  # Print the selected split name.
  fprint("Using split \"" + splitName + "\".")

  # Find the best model checkpoint path from the configuration or use a specific checkpoint if provided.
  specificCheckpointPath = config.get("SpecificCheckpointPath", None)
  if (specificCheckpointPath is not None):
    # Use the specific checkpoint and resolve the experiment and run names from its path.
    modelCheckpointPath = specificCheckpointPath
    # Resolve the run folder holding the specific checkpoint.
    checkpointRunFolder = Path(modelCheckpointPath).parent
    # Resolve the experiment folder name holding the run folder.
    bestExperimentName = checkpointRunFolder.parent.name
    # Resolve the run folder name of the specific checkpoint.
    bestRunName = checkpointRunFolder.name
  else:
    # If no specific checkpoint is provided use the best checkpoint from the RawResults csv file.
    csvRawPath = Path(baseOutputDir) / "RawResults.csv"
    if (not csvRawPath.exists()):
      # Raise an error if the raw results file is missing.
      raise FileNotFoundError(
        "`RawResults.csv` not found at " + str(csvRawPath) + ". Cannot determine best model checkpoint.")
    # Read the raw results into a Pandas DataFrame.
    records = pd.read_csv(csvRawPath)
    # Filter records for the specified split and find the best model based on validation accuracy.
    splitRecords = records[records["SplitName"] == splitName.lower().capitalize()]
    if (splitRecords.empty):
      # Raise an error if no records match the specified split.
      raise ValueError("No records found for split \"" + splitName + "\" in `RawResults.csv`.")
    # Identify the index of the best record based on weighted accuracy.
    bestRecordIdx = splitRecords.loc[splitRecords["Weighted Accuracy"].idxmax()]
    # Resolve the best experiment name from the best record.
    bestExperimentName = bestRecordIdx["ExperimentName"]
    # Resolve the best run name from the best record.
    bestRunName = bestRecordIdx["RunName"]
    # Compose the best model checkpoint path from the resolved names.
    modelCheckpointPath = Path(baseOutputDir) / bestExperimentName / bestRunName / "FinalModel.pt"
    if (not Path(modelCheckpointPath).exists()):
      # Raise an error if the composed checkpoint path does not exist.
      raise FileNotFoundError(
        "Best model checkpoint not found at " + str(modelCheckpointPath) + ". Please check the path.")
  # Print the resolved model checkpoint path.
  fprint("Using model checkpoint: " + str(modelCheckpointPath) + ".")

  # Define the output directory for the results based on the best model experiment and run names.
  outputDirectory = Path(baseOutputDir) / bestExperimentName / bestRunName / "Robustness"
  # Resolve the model name from the experiment folder name.
  modelName = bestExperimentName.split("-")[1]
  # Print the detected model name.
  fprint("Detected model name: " + modelName + ".")

  # Determine effective image size based on model.
  imageSize = int(config.get("ImageSize", 224))
  # Initialize the effective image size variable.
  effectiveImageSize = imageSize
  if (modelName == "SwinTransformerV2" or modelName == "SwinV2"):
    # Override the image size for Swin Transformer V2 models.
    effectiveImageSize = 256
    # Print the image size override confirmation.
    fprint("Detected SwinTransformerV2. Overriding image size to " + str(effectiveImageSize) + ".")

  # Create the data pipeline to get class names.
  pipeline = PyTorchFolderBasedDataPipeline(dataDir=datasetPath, imageSize=effectiveImageSize)
  # Build the model architecture.
  model, _ = BuildViTModel(modelName, len(pipeline.classNames), device, effectiveImageSize)
  # Load the model weights from the checkpoint.
  model = LoadModel(model, modelCheckpointPath, device)
  # Set the model to evaluation mode.
  model.eval()
  # Move the model to the designated computation device.
  model = model.to(device)
  # Run the robustness analysis with the configuration-driven evaluation grid.
  RunRobustnessAnalysis(
    model,
    datasetPath,
    outputDirectory,
    effectiveImageSize,
    pipeline.classNames,
    device,
    perturbationsList=perturbationsList,
    severityLevels=severityLevels,
    maxSamples=maxSamples,
    subsetName=subsetName,
    figureDpi=figureDpi,
    samplingMode=samplingMode,
    samplingSeed=samplingSeed,
  )
  # Shut down the data pipeline to stop its persistent workers before the interpreter exits.
  pipeline.Shutdown()
