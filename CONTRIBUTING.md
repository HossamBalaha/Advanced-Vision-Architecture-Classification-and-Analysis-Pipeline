# Contributing to the Advanced Vision Architecture Classification and Analysis Pipeline

Thank you for your interest in contributing. This document explains how to propose changes to this repository.
By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## How Can I Contribute?

- **Reporting a bug:** open a GitHub Issue with the phase script name, the exact command line, the relevant
  part of `config.pytorch.yaml` (with dataset paths removed), the full traceback, and the environment (Python, PyTorch,
  and CUDA versions).
- **Suggesting an enhancement:** open a GitHub Issue describing the motivation, the affected phase, and the
  expected behavior. Enhancements that add a new configurable behavior should propose a yaml key and its
  default value.
- **Proposing a change:** open a pull request. Keep one logical change per pull request and reference the
  related issue when one exists.

## Getting Started

1. Follow the environment setup in the [README](README.md#environment-setup) (Python 3.9 or newer and the
   libraries listed in `requirements.txt`).
2. Use a small dataset or a reduced `MaxImagesPerClass`/`NumEpochs` configuration when iterating, so a full run
   stays fast.
3. Reproduce the behavior you want to change before writing code, so you can verify your fix against it.

## Project Conventions

This repository follows a strict one-phase-one-script architecture. Read [ARCHITECTURE.md](ARCHITECTURE.md)
before changing anything structural. The non-negotiable rules:

1. **One phase, one standalone script.** Every phase is a self-contained `Phase<N>_<Name>.py` (or
   `AltPhase<N>_<Name>.py` for the alternative studies). There is no shared `src/` or `utils/` package, and
   cross-phase imports are not introduced.
2. **A single configuration source.** Every phase reads `config.pytorch.yaml` through the one optional
   `--config` argument. New behavior belongs behind a new yaml key with a sensible default, inside the owning
   phase's section, so the section can be omitted entirely. Pure-`argparse` interfaces are not used.
3. **Artifact chaining.** Later phases resolve their inputs from `RawResults.csv` and the experiment
   artifacts; never guess or hardcode input paths.
4. **Real class names** must be resolved from the dataset directories in every figure and table, keeping the
   generic `Class-<i>` naming only as the fallback.

### Code Style

- `camelCase` for variables and `CamelCase` for functions, classes, file names, and dictionary keys.
- Double quotes `""` instead of single quotes `''`, except inside docstrings.
- Parentheses `()` with every `if` statement.
- A descriptive comment above each logical executable statement or block, and every comment ends with a
  period.

### Documentation

A change is not complete until its documentation is updated:

- Update the relevant section of `README.md` (the configuration guide, the phase behavior, or the outputs).
- Update the phase inventory and artifact-flow tables in `ARCHITECTURE.md` if a phase, a yaml section, or an
  artifact changes.
- Update `Commands.md` if the execution sequence changes.
- Update the `docs/` pages (the phase inventory table, the getting-started guide) when a phase or its
  configuration section changes, so the ReadTheDocs handbook never drifts from the repository.
- Add an entry to `CHANGELOG.md` (Keep a Changelog style, newest entries first, one section per release);
  record follow-up or known-issue entries in `UPDATES.md` when the maintainer merges them.

## Submitting Changes

1. Verify your change: run `python -m py_compile <ChangedFiles>.py`, then run the affected phase end to end
   on a small configuration, and confirm the outputs are as described. When your change touches the
   configuration contract or the governance files, also run `python scripts/VerifyConfig.py` and
   `python .github/scripts/CheckRepo.py` (the same checks CI runs).
2. Make sure you have not committed experiment outputs, checkpoints (`*.pth`, `*.pt`), datasets, or local
   paths. The `.gitignore` covers the common cases; check `git status` before committing.
3. Write a clear commit message describing what changed and why.
4. Open the pull request with a short summary, the verification you performed, and any output screenshots or
   tables that demonstrate the change.

Unless you specify otherwise, contributions will be accepted under the terms of the repository
[LICENSE](LICENSE) (Academic and Non-Commercial).
