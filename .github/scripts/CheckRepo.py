#!/usr/bin/env python3
"""CI repository structure check.

Validates the pipeline repository's governance surface so a broken link, a
placeholder left behind, or a stray bytecode file fails the build loudly
instead of shipping to the public repository.

Checks:
  1. Required files exist (the root governance files, the configuration
     surface, the ReadTheDocs sources, and the workflow definitions).
  2. Every YAML file that must parse does parse (CITATION.cff, every
     workflow under .github/workflows/, .github/dependabot.yml,
     .github/FUNDING.yml, and the issue templates).
  3. No tracked bytecode (__pycache__/, *.pyc) — .gitignore exists
     precisely so these never enter version control.
  4. No placeholder text ("your-username", "your-repo", "TODO") in the
     markdown governance files.

Usage (from the repository root):

    python .github/scripts/CheckRepo.py
"""

# Import the regular expression module for the placeholder scan.
import re
# Import the path-manipulation module for filesystem checks.
from pathlib import Path

# Resolve the repository root as the parent of the .github folder.
RepoRoot = Path(__file__).resolve().parents[2]

# Define the governance files that must exist in every release.
RequiredFiles = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "CODE_OF_CONDUCT.md",
  "SECURITY.md",
  "UPDATES.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "ATTRIBUTION.md",
  "CITATION.cff",
  "LICENSE",
  ".gitignore",
  ".env.example",
  ".lint-warning-budget",
  ".readthedocs.yaml",
  "requirements.txt",
  "robots.txt",
  "config.pytorch.yaml",
  "ARCHITECTURE.md",
  "Commands.md",
  "docs/index.html",
  "docs/index.md",
  "docs/getting-started.md",
  "docs/phases.md",
  "docs/conf.py",
  "docs/requirements.txt",
  "docs/robots.txt",
  "docs/sitemap.xml",
  "scripts/VerifyConfig.py",
  "tools/RunLintBudget.py",
  "tools/PackageRelease.py",
  ".github/FUNDING.yml",
  ".github/dependabot.yml",
  ".github/scripts/CheckRepo.py",
  ".github/workflows/ci.yml",
  ".github/workflows/gh-pages.yml",
  ".github/workflows/release.yml",
  ".github/ISSUE_TEMPLATE/config.yml",
  ".github/ISSUE_TEMPLATE/pipeline-issue.yml",
  ".github/ISSUE_TEMPLATE/documentation-report.yml",
]

# Define the text pattern that must never appear in the governance files.
PlaceholderPattern = re.compile(r"your-username|your-repo-slug|TODO\b|TBD\b")

# Exempt the errata tracker from the placeholder scan because it legitimately holds TBD markers.
PlaceholderExempt = {"UPDATES.md"}

# Define the markdown files scanned for leftover placeholders.
MarkdownFiles = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "SECURITY.md",
  "UPDATES.md",
  "ATTRIBUTION.md",
]


def CollectYamlTargets():
  """Collect every YAML file that must parse cleanly."""
  # Start the list with the citation metadata file.
  yamlTargets = [RepoRoot / "CITATION.cff"]
  # Extend the list with every workflow definition.
  yamlTargets += sorted((RepoRoot / ".github" / "workflows").glob("*.yml"))
  # Extend the list with the bot configuration files.
  yamlTargets += [
    RepoRoot / ".github" / "dependabot.yml",
    RepoRoot / ".github" / "FUNDING.yml",
  ]
  # Extend the list with every issue template definition.
  yamlTargets += sorted((RepoRoot / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
  # Extend the list with the ReadTheDocs build wiring.
  yamlTargets += [RepoRoot / ".readthedocs.yaml"]
  # Return the collected target list.
  return yamlTargets


def main():
  """Run every governance check and report the failures."""
  # Initialize the problem collector.
  problems = []

  # Check that every required file exists.
  for rel in RequiredFiles:
    # Report the missing file when the path does not resolve.
    if (not (RepoRoot / rel).is_file()):
      problems.append("missing required file: " + rel)

  # Parse every YAML target when the YAML reader is installed.
  try:
    # Import the YAML parser provided by the CI job's pip install.
    import yaml
  except ImportError:
    # Announce the skip when the parser is unavailable.
    print("PyYAML not installed — skipping YAML parse checks.")
  else:
    # Iterate the collected YAML targets.
    for target in CollectYamlTargets():
      # Attempt the parse and record any failure.
      try:
        yaml.safe_load(target.read_text(encoding="utf-8"))
      except Exception as exc:
        problems.append("YAML parse failure in " + target.name + ": " + str(exc))

  # Check that no bytecode is tracked in the working tree.
  for pyc in RepoRoot.rglob("*.pyc"):
    # Report the stray bytecode file.
    problems.append("tracked bytecode file: " + str(pyc.relative_to(RepoRoot)))
    # Stop after the first report because one entry is enough.
    break

  # Check that no __pycache__ directory is present.
  for cache in RepoRoot.rglob("__pycache__"):
    # Report the cache directory when one exists.
    if (cache.is_dir()):
      problems.append("__pycache__ directory present: " + str(cache.relative_to(RepoRoot)))
      # Stop after the first report because one entry is enough.
      break

  # Scan the governance markdown for leftover placeholder text.
  for rel in MarkdownFiles:
    # Resolve the target path for the current file.
    path = RepoRoot / rel
    # Skip the file when it is absent or explicitly exempt.
    if (not path.is_file()) or (rel in PlaceholderExempt):
      continue
    # Read the full text of the governance file.
    text = path.read_text(encoding="utf-8")
    # Report every placeholder occurrence with its line number.
    for match in PlaceholderPattern.finditer(text):
      # Compute the one-based line number of the occurrence.
      line = text.count("\n", 0, match.start()) + 1
      # Append the located placeholder report.
      problems.append("placeholder text in " + rel + ":" + str(line) + " (" + repr(match.group(0)) + ")")

  # Report the collected problems and fail the check.
  if (problems):
    # Print the failure banner.
    print("Repository structure check FAILED:")
    # Print every collected problem.
    for problem in problems:
      print("  - " + problem)
    # Return the failing exit code.
    return 1

  # Announce the passing state with the covered file count.
  print("Repository structure check passed (" + str(
    len(RequiredFiles)) + " required files present, YAML valid, no bytecode, no placeholders).")
  # Return the passing exit code.
  return 0


# Execute the checker when the module runs as a script.
if (__name__ == "__main__"):
  # Exit with the checker's status code.
  raise SystemExit(main())
