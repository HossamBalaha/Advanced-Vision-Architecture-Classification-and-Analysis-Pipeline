#!/usr/bin/env python3
"""Pipeline configuration validator.

Reads `config.pytorch.yaml`, checks that the essential top-level keys are
present with the right types, flags the repository placeholder paths that
must be replaced before a real run, and lists the optional analysis
sections it recognized. Run it before the first training run — it is the
fastest way to catch a broken configuration without waiting for Phase 1
to reach the dataloader.

Usage (from the repository root):

    python scripts/VerifyConfig.py
    python scripts/VerifyConfig.py --config path/to/config.pytorch.yaml

Exit codes:
  0 — the configuration is structurally valid (warnings may still print).
  1 — the configuration is missing keys, mistyped, or unparsable.
"""

# Import the command-line argument parser module.
import argparse
# Import the operating-system module for path handling.
import os
# Import the YAML reader for the configuration file.
import yaml

# Define the essential top-level keys every run requires.
EssentialKeys = [
  "DataDir",
  "OutputDir",
  "ModelName",
  "Optimizer",
  "LossFunction",
  "LearningRate",
  "ImageSize",
  "BatchSize",
  "NumEpochs",
  "Device",
  "Seeds",
  "StatMetric",
]

# Define the optional analysis sections the phases may read.
OptionalSections = [
  "DataSplit",
  "MultiTrials",
  "XAI",
  "Calibration",
  "Robustness",
  "ThresholdAnalysis",
  "ErrorStability",
  "AblationEffect",
  "UncertaintyDecomposition",
  "DatasetCartography",
  "SelectivePrediction",
  "EfficiencyPareto",
  "OrdinalAgreement",
  "ModelZoo",
  "Fusion",
]

# Define the placeholder path prefix shipped in the repository template.
PlaceholderPathPrefix = "/path/to/"

# Define the typing contract for the keys that carry simple types.
# The grid factors (Optimizer, LossFunction) accept a list or a single name.
TypeContract = {
  "DataDir"     : str,
  "OutputDir"   : str,
  "LossFunction": (list, str),
  "Optimizer"   : (dict, list, str),
  "StatMetric"  : str,
  "Device"      : str,
  "LearningRate": (int, float),
  "ImageSize"   : int,
  "BatchSize"   : int,
  "NumEpochs"   : int,
  "Patience"    : int,
  "ModelName"   : list,
  "Seeds"       : list,
}


def LoadConfiguration(configPath):
  """Parse the YAML configuration from the requested path."""
  # Read the configuration text with the UTF-8 encoding.
  with open(configPath, "r", encoding="utf-8") as handle:
    # Parse the YAML document into the configuration dictionary.
    return yaml.safe_load(handle)


def ValidateEssentials(config):
  """Check the essential keys and their types; return the problem list."""
  # Initialize the problem collector.
  problems = []

  # Check every essential key for presence.
  for key in EssentialKeys:
    # Report the missing essential key.
    if (key not in config):
      problems.append("missing essential key: " + key)

  # Check the typing contract for every present key.
  for key, expectedType in TypeContract.items():
    # Skip the keys absent from the configuration.
    if (key not in config):
      continue
    # Read the current value for the key.
    value = config[key]
    # Normalize the expected types into a tuple for isinstance.
    typeTuple = (expectedType,) if (isinstance(expectedType, tuple)) else (expectedType,)
    # Report the type mismatch with the observed Python type.
    if (not isinstance(value, typeTuple)):
      problems.append("key " + key + " expects " + repr(expectedType) + " but found " + type(value).__name__)

  # Check that the model grid is a non-empty list of names.
  if ("ModelName" in config):
    # Read the model grid value.
    modelName = config["ModelName"]
    # Report an empty or non-list grid.
    if (isinstance(modelName, list) and (len(modelName) == 0)):
      problems.append("ModelName must list at least one architecture")
    # Report a model entry that is not a plain string.
    if (isinstance(modelName, list)):
      for entry in modelName:
        # Report the non-string grid entry.
        if (not isinstance(entry, str)):
          problems.append("ModelName entry " + repr(entry) + " must be a string")

  # Check that the optimizer and loss grids carry at least one name when listed.
  for gridKey in ("Optimizer", "LossFunction"):
    # Skip the keys absent from the configuration.
    if (gridKey not in config):
      continue
    # Read the grid value for the key.
    gridValue = config[gridKey]
    # Report an empty grid list.
    if (isinstance(gridValue, list) and (len(gridValue) == 0)):
      problems.append(gridKey + " must list at least one option when given as a list")
    # Report a non-string grid entry.
    if (isinstance(gridValue, list)):
      for entry in gridValue:
        # Report the non-string grid entry.
        if (not isinstance(entry, str)):
          problems.append(gridKey + " entry " + repr(entry) + " must be a string")

  # Check that the seed list carries at least one integer seed.
  if ("Seeds" in config):
    # Read the seed list value.
    seeds = config["Seeds"]
    # Report a seed list that is empty or scalar.
    if (not isinstance(seeds, list)):
      problems.append("Seeds must be a list of integers")
    elif (len(seeds) == 0):
      problems.append("Seeds must list at least one seed")

  # Return the collected problems.
  return problems


def CollectWarnings(config):
  """Collect the human-facing warnings for values that look unset."""
  # Initialize the warning collector.
  warnings = []

  # Warn about the untouched dataset path placeholder.
  if ("DataDir" in config):
    # Read the configured dataset path.
    dataDir = str(config["DataDir"])
    # Warn when the placeholder prefix survives.
    if (dataDir.startswith(PlaceholderPathPrefix)):
      warnings.append("DataDir is still the repository placeholder — set it to your dataset root before a real run")

  # Warn about the untouched output path placeholder.
  if ("OutputDir" in config):
    # Read the configured output path.
    outputDir = str(config["OutputDir"])
    # Warn when the placeholder prefix survives.
    if (outputDir.startswith(PlaceholderPathPrefix)):
      warnings.append(
        "OutputDir is still the repository placeholder — set it to your experiments folder before a real run")

  # Warn about a training grid configured for smoke-test depth.
  if ("NumEpochs" in config):
    # Read the configured epoch budget.
    numEpochs = config["NumEpochs"]
    # Warn when the one-epoch smoke-test default survives.
    if (numEpochs == 1):
      warnings.append("NumEpochs is 1 (the shipped smoke-test default) — raise it for a real training run")

  # Warn about an unset computation device.
  if ("Device" in config):
    # Read the configured computation device.
    device = str(config["Device"])
    # Warn when the device is configured for GPU without availability knowledge.
    if (device == "cuda"):
      warnings.append("Device is cuda — the run will fail on machines without a CUDA-capable GPU")

  # Return the collected warnings.
  return warnings


def main():
  """Run the configuration validation and report the outcome."""
  # Create the command-line argument parser.
  parser = argparse.ArgumentParser(description="Validate config.pytorch.yaml before a pipeline run.")
  # Add the optional configuration path argument.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the pipeline configuration file (default: config.pytorch.yaml).",
  )
  # Parse the provided command-line arguments.
  args = parser.parse_args()

  # Resolve the configuration path relative to the repository root.
  scriptDir = os.path.dirname(os.path.abspath(__file__))
  repoRoot = os.path.dirname(scriptDir)
  configPath = args.config if (os.path.isabs(args.config)) else os.path.join(repoRoot, args.config)

  # Fail fast when the configuration file is absent.
  if (not os.path.isfile(configPath)):
    # Print the missing-file error.
    print("ERROR: configuration file not found: " + configPath)
    # Return the failing exit code.
    return 1

  # Parse the YAML configuration with a guarded read.
  try:
    # Load the parsed configuration dictionary.
    config = LoadConfiguration(configPath)
  except yaml.YAMLError as exc:
    # Print the parse failure with its location.
    print("ERROR: configuration does not parse as YAML: " + str(exc))
    # Return the failing exit code.
    return 1

  # Fail fast when the parsed document is not a mapping.
  if (not isinstance(config, dict)):
    # Print the top-level type error.
    print("ERROR: configuration root must be a YAML mapping (found " + type(config).__name__ + ")")
    # Return the failing exit code.
    return 1

  # Validate the essential keys and their types.
  problems = ValidateEssentials(config)
  # Collect the human-facing warnings for unset-looking values.
  warnings = CollectWarnings(config)
  # Collect the recognized optional sections present in the file.
  presentSections = [section for section in OptionalSections if (section in config)]

  # Report the validation outcome.
  if (problems):
    # Print the failure banner.
    print("Configuration check FAILED (" + str(len(problems)) + " problem(s)):")
    # Print every collected problem.
    for problem in problems:
      print("  - " + problem)
    # Return the failing exit code.
    return 1

  # Print the passing summary with the essential-key count.
  print("Configuration check passed: " + configPath)
  print("  Essential keys present: " + str(len(EssentialKeys)))
  print("  Recognized optional sections: " + (", ".join(presentSections) if (presentSections) else "none"))

  # Print every collected warning for the user to review.
  if (warnings):
    # Print the warning banner.
    print("WARNINGS (the configuration is valid, but review these before a real run):")
    # Print every collected warning.
    for warning in warnings:
      print("  - " + warning)

  # Return the passing exit code.
  return 0


# Execute the validator when the module runs as a script.
if (__name__ == "__main__"):
  # Exit with the validator's status code.
  raise SystemExit(main())
