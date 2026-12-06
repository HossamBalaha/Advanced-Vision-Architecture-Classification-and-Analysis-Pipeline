#!/usr/bin/env python3
"""Local release packaging — the local twin of the release workflow.

Builds the downloadable archive exactly like `.github/workflows/release.yml`
does in CI: the repository tree minus the version-control and CI internals,
packaged as a ZIP named after the requested version tag, plus a SHA-256
checksum file. Use it to prepare or verify a release without pushing a tag.

Usage (from the repository root):

    python tools/PackageRelease.py --version 2026-12-07
    python tools/PackageRelease.py --version 2026-12-07 --output ReleaseArtifacts
"""

# Import the command-line argument parser module.
import argparse
# Import the hashing module for the SHA-256 checksum.
import hashlib
# Import the ZIP archive writer.
import zipfile
# Import the path module for portable path joins.
from pathlib import Path

# Resolve the repository root as the parent of the tools folder.
RepoRoot = Path(__file__).resolve().parents[1]

# Define the archive name prefix shared with the release workflow.
ArchivePrefix = "Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline"

# Define the directory fragments excluded from the shipped archive.
ExcludedFragments = [".git/", ".github/", "__pycache__/"]

# Define the file suffixes excluded from the shipped archive.
ExcludedSuffixes = [".pyc", ".zip"]

# Define the files excluded from the shipped archive by exact name.
ExcludedNames = ["SHA256SUMS.txt", ".DS_Store", "Thumbs.db"]


def ShouldExclude(relativePath):
  """Decide whether a repository file is excluded from the archive."""
  # Normalize the path to forward slashes for the platform-portable check.
  normalizedPath = relativePath.as_posix() + ("/" if (relativePath.is_dir()) else "")
  # Exclude the file when its path carries an excluded directory fragment.
  if (any(fragment in ("/" + normalizedPath + "/") for fragment in ExcludedFragments)):
    return True
  # Exclude the file when its name carries an excluded suffix.
  if (any(relativePath.name.endswith(suffix) for suffix in ExcludedSuffixes)):
    return True
  # Exclude the file when its exact name is on the exclusion list.
  if (relativePath.name in ExcludedNames):
    return True
  # Keep the file in the archive.
  return False


def BuildArchive(version, outputPath):
  """Package the repository tree into the versioned ZIP archive."""
  # Resolve the output directory and create it when missing.
  outputDir = RepoRoot / outputPath
  outputDir.mkdir(parents=True, exist_ok=True)
  # Compose the archive path from the prefix and the version tag.
  archivePath = outputDir / (ArchivePrefix + "-v" + version + ".zip")
  # Initialize the packaged-file counter.
  packagedCount = 0
  # Write the ZIP archive with the deterministic writer.
  with zipfile.ZipFile(archivePath, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    # Walk the repository tree from the root.
    for sourcePath in sorted(RepoRoot.rglob("*")):
      # Skip directories and symbolic links entirely.
      if (sourcePath.is_dir() or sourcePath.is_symlink()):
        continue
      # Compute the repository-relative path of the candidate.
      relativePath = sourcePath.relative_to(RepoRoot)
      # Skip the file when it matches an exclusion rule.
      if (ShouldExclude(relativePath)):
        continue
      # Write the file under its forward-slash relative path.
      archive.write(sourcePath, relativePath.as_posix())
      # Increment the packaged-file counter.
      packagedCount += 1
  # Return the archive path with the packaged-file count.
  return archivePath, packagedCount


def WriteChecksum(archivePath):
  """Write the SHA-256 checksum file beside the archive."""
  # Read the full archive bytes for the digest.
  archiveBytes = archivePath.read_bytes()
  # Compute the SHA-256 digest of the archive.
  digest = hashlib.sha256(archiveBytes).hexdigest()
  # Compose the checksum file path beside the archive.
  checksumPath = archivePath.with_name("SHA256SUMS.txt")
  # Write the digest with the archive file name for `sha256sum -c`.
  checksumPath.write_text(digest + "  " + archivePath.name + "\n", encoding="utf-8")
  # Return the checksum path with the digest.
  return checksumPath, digest


def main():
  """Run the local release packaging."""
  # Create the command-line argument parser.
  parser = argparse.ArgumentParser(description="Package the pipeline repository into a versioned release ZIP.")
  # Add the required version argument for the archive name.
  parser.add_argument("--version", type=str, required=True, help="Release version (for example 2026-12-07).")
  # Add the optional output directory argument.
  parser.add_argument("--output", type=str, default="ReleaseArtifacts",
                      help="Output directory for the archive (default: ReleaseArtifacts).")
  # Parse the provided command-line arguments.
  args = parser.parse_args()

  # Build the versioned archive and count the packaged files.
  archivePath, packagedCount = BuildArchive(args.version, args.output)
  # Write the checksum file beside the archive.
  checksumPath, digest = WriteChecksum(archivePath)

  # Report the packaging outcome.
  print("Packaged " + str(packagedCount) + " files into " + str(archivePath))
  print("SHA-256: " + digest)
  print("Checksum written to " + str(checksumPath))
  print("Verify locally with: sha256sum -c " + str(checksumPath.name))
  # Return the successful exit code.
  return 0


# Execute the packager when the module runs as a script.
if (__name__ == "__main__"):
  # Exit with the packager's status code.
  raise SystemExit(main())
