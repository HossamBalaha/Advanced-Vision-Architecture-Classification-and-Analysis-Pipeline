#!/usr/bin/env python3
"""Lint warning budget enforcement — the ratchet contract.

Reads the budget number from `.lint-warning-budget` (the last
non-comment line), runs the available lint pass over the repository's
Python sources, and enforces the contract:

  - Errors ALWAYS fail the run, budget or no budget.
  - Warnings fail the run only when the total count EXCEEDS the budget
    — which means zero NEW warnings are allowed, ever.
  - The budget may only move DOWN: fix some warnings, verify the new
    lower count, then lower the number in .lint-warning-budget to match.

The lint pass uses pyflakes when it is importable (the same checker the
repository's verification notes cite) and falls back to `compileall`
syntax checking when it is not, so the ratchet always runs somewhere.

Usage (from the repository root):

    python tools/RunLintBudget.py
"""

# Import the command-line exit interface.
import sys
# Import the path module for repository walking.
from pathlib import Path

# Resolve the repository root as the parent of the tools folder.
RepoRoot = Path(__file__).resolve().parents[1]

# Define the lint budget file at the repository root.
BudgetFile = RepoRoot / ".lint-warning-budget"

# Define the directories that hold lintable Python sources.
SourceDirs = [".", "scripts", "tools", ".github/scripts"]


def ReadBudget():
  """Read the warning budget from the ratchet file's last value line."""
  # Fail loudly when the budget file is absent.
  if (not BudgetFile.is_file()):
    # Print the missing-file error.
    print("ERROR: .lint-warning-budget not found at the repository root.")
    # Return the failing sentinel budget.
    return -1
  # Read the budget file text with the UTF-8 encoding.
  lines = BudgetFile.read_text(encoding="utf-8").splitlines()
  # Walk the file bottom-up for the last non-comment value line.
  for line in reversed(lines):
    # Normalize the whitespace of the candidate line.
    candidate = line.strip()
    # Skip blank and comment lines.
    if (candidate == "" or candidate.startswith("#")):
      continue
    # Return the parsed budget integer.
    return int(candidate)
  # Report the empty budget file and return the failing sentinel.
  print("ERROR: .lint-warning-budget carries no budget value.")
  return -1


def CollectPythonFiles():
  """Collect every Python source file covered by the ratchet."""
  # Initialize the file collector.
  files = []
  # Walk every configured source directory.
  for sourceDir in SourceDirs:
    # Resolve the absolute directory path.
    directory = RepoRoot / sourceDir
    # Skip directories that do not exist in this checkout.
    if (not directory.is_dir()):
      continue
    # Extend the collector with the directory's Python files.
    files.extend(sorted(directory.glob("*.py")))
  # Return the collected, deduplicated file list.
  return sorted(set(files))


def RunPyflakes(files):
  """Run the pyflakes pass and return (errorCount, warningCount)."""
  # Import the pyflakes checker modules inside a guarded import.
  from pyflakes.api import checkPath
  from pyflakes.reporter import Reporter

  # Accumulate the reported error and warning counts.

  # Define a counting reporter subclass.
  class CountingReporter(Reporter):
    # Initialize the counters in addition to the base state.
    def __init__(self, warningStream, errorStream):
      # Call the base reporter initializer.
      super().__init__(warningStream, errorStream)
      # Initialize the unexpected-error counter.
      self.unexpectedErrors = 0
      # Initialize the syntax-error counter.
      self.syntaxErrors = 0
      # Initialize the flake-warning counter.
      self.flakeMessages = 0

    # Count unexpected errors (unreadable files and the like).
    def unexpectedError(self, filename, msg):
      # Increment the unexpected-error counter.
      self.unexpectedErrors += 1
      # Delegate to the base reporter's output.
      super().unexpectedError(filename, msg)

    # Count syntax errors.
    def syntaxError(self, filename, msg, lineno, offset, text):
      # Increment the syntax-error counter.
      self.syntaxErrors += 1
      # Delegate to the base reporter's output.
      super().syntaxError(filename, msg, lineno, offset, text)

    # Count flake warnings.
    def flake(self, message):
      # Increment the flake-warning counter.
      self.flakeMessages += 1
      # Delegate to the base reporter's output.
      super().flake(message)

  # Create the counting reporter bound to the console streams.
  reporter = CountingReporter(sys.stdout, sys.stderr)
  # Run the pyflakes check over every collected file.
  for path in files:
    # Check the single file with the counting reporter.
    checkPath(str(path), reporter)
  # Sum the hard errors and return them with the warning count.
  errors = reporter.unexpectedErrors + reporter.syntaxErrors
  return errors, reporter.flakeMessages


def RunCompileall(files):
  """Run the compileall fallback pass and return (errorCount, warningCount)."""
  # Initialize the syntax-error counter.
  errors = 0
  # Compile every collected file with a guarded in-memory loop.
  for path in files:
    # Attempt the in-memory syntax compilation of the source text.
    try:
      # Read the source text of the file with the UTF-8 encoding.
      source = path.read_text(encoding="utf-8")
      # Compile the source into an in-memory code object.
      compile(source, str(path), "exec")
    except (SyntaxError, UnicodeDecodeError):
      # Increment the error counter on the failing file.
      errors += 1
  # The fallback reports zero warnings (syntax errors count as errors).
  return errors, 0


def main():
  """Run the ratchet and enforce the budget contract."""
  # Read the warning budget from the ratchet file.
  budget = ReadBudget()
  # Fail the run when the budget file is unusable.
  if (budget < 0):
    return 1
  # Collect the lintable Python sources.
  files = CollectPythonFiles()
  # Fail the run when no sources were found.
  if (len(files) == 0):
    print("ERROR: no Python sources found to lint.")
    return 1

  # Prefer the pyflakes pass and fall back to the syntax check.
  try:
    # Run the pyflakes checker over the sources.
    errors, warnings = RunPyflakes(files)
    # Record the pass name for the report.
    passName = "pyflakes"
  except ImportError:
    # Run the compileall fallback over the sources.
    errors, warnings = RunCompileall(files)
    # Record the fallback pass name for the report.
    passName = "compileall"

  # Report the counts against the budget.
  print("Lint budget ratchet (" + passName + " over " + str(len(files)) + " files):")
  print("  errors:   " + str(errors))
  print("  warnings: " + str(warnings) + " (budget: " + str(budget) + ")")

  # Errors always fail the run regardless of the budget.
  if (errors > 0):
    print("FAILED: lint errors are present — errors always fail, budget or no budget.")
    return 1
  # Warnings fail the run only when they exceed the budget.
  if (warnings > budget):
    print("FAILED: warnings exceed the budget — fix the new warnings or lower the debt first.")
    return 1

  # Announce the passing state.
  print("PASSED: no errors and warnings within the budget.")
  return 0


# Execute the ratchet when the module runs as a script.
if (__name__ == "__main__"):
  # Exit with the ratchet's status code.
  raise SystemExit(main())
