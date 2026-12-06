"""Sphinx configuration for the pipeline documentation.

The pages are plain Markdown parsed by MyST and rendered with the Furo
theme. See docs/requirements.txt for the pinned toolchain and
.readthedocs.yaml for how ReadTheDocs invokes this build.
"""

# -- Project information -----------------------------------------------------

# Define the project title shown across the documentation.
project = "Advanced Vision Architecture Classification and Analysis Pipeline"
# Define the author credited on every page.
author = "Hossam Magdy Balaha"
# Define the copyright line carried by the documentation footer.
copyright = "© Hossam Magdy Balaha — Academic and Non-Commercial License"

# The version is NOT typed by hand — it is read from the repository's
# CITATION.cff (the same single source of truth the release workflow's
# tag gate follows). ReadTheDocs builds the docs from the pushed
# branch/tag, so building after a release automatically shows that
# release's version here; a stale hand-typed number can never drift
# from the shipped release again.
# Import the regular expression module for the version extraction.
import re
# Import the path module for reading the citation file.
from pathlib import Path

# Resolve the repository root as the parent of the docs folder.
RepoRoot = Path(__file__).resolve().parent.parent

# Read the release version from the citation file with a guarded block.
try:
  # Read the full citation file text with the UTF-8 encoding.
  CffText = (RepoRoot / "CITATION.cff").read_text(encoding="utf-8")
  # Search the citation text for the version field.
  CffMatch = re.search(r'^version:\s*"?([^"\n]+)"?', CffText, re.M)
  # Extract the matched version or fall back to the empty string.
  CffVersion = CffMatch.group(1).strip() if (CffMatch) else ""
except Exception:
  # Fall back to the empty version when the citation file is unreadable.
  CffVersion = ""

# Define the short and full documentation versions.
version = CffVersion or "2026-12-07"
release = CffVersion or "2026-12-07"

# -- General configuration ---------------------------------------------------

# Register the Markdown parser as the only needed extension.
extensions = [
  "myst_parser",
]

# -- MyST (Markdown) options -------------------------------------------------

# Create anchor links for the first three heading levels.
myst_heading_anchors = 3

# Keep the extension set minimal — plain Markdown plus the core MyST
# directives (the {note}/{tip}/{warning} admonition blocks) covers every
# page of this documentation set.
myst_enable_extensions = []

# -- Options for HTML output ---------------------------------------------------

# Select the Furo theme for the rendered pages.
html_theme = "furo"
# Define the browser tab title for every page.
html_title = "Advanced Vision Architecture Classification and Analysis Pipeline"

# Canonical URL of the published documentation (ReadTheDocs).
# The live ReadTheDocs project slug is "advanced-vision-classification-and-analysis-pipeline"
# (without "Architecture") — this is the exact URL the project serves on, kept
# verbatim so the canonical tags never point at a nonexistent host.
html_baseurl = "https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/"

# Furo's view/edit-on-GitHub buttons for every page.
html_theme_options = {
  "source_repository"  : "https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline",
  "source_branch"      : "master",
  "source_directory"   : "docs/",
  "top_of_page_buttons": ["view", "edit"],
}
