# Pipeline — Updates, Known Issues & Fixes

## Purpose

This file is the single canonical tracker for planned updates, reported bugs, phase-script
fixes, small improvements, and known-issue workarounds for the **Advanced Vision
Architecture Classification and Analysis Pipeline**.

We use this file to record all changes that affect phase scripts, the configuration
contract, and artifact handling to ensure maximum reproducibility for researchers.

## IMPORTANT: Single-Writer Policy

- This file is intended to be edited **only by the primary maintainer/author (Hossam Magdy
  Balaha)**. All official updates and fixes will be recorded here.
- **Contributors:** Please open GitHub Issues (or PRs) to propose changes. Do not edit this
  file or core phase scripts directly without a linked entry here and explicit approval
  from the maintainer.
- If a PR modifies code that affects statistical reproducibility (for example, changing a
  bootstrap default, an aggregation rule, or a metric definition), the maintainer will add
  an entry under `Open` or `Fixed` documenting the change and its rationale.

## How to Use This File (Recommended Workflow)

1. **Reporting:** When an issue is reported (through the *Pipeline issue* template), an
   `Open` entry is added with a concise title, the affected phase script(s), and
   reproduction steps.
2. **Fixing:** When a fix is implemented and merged, the entry is moved to `Fixed` with
   the date, a short description of the fix, and a commit/PR reference.
3. **Workarounds:** For recurring environmental problems or library-specific quirks, use
   the `Known Issues / Workarounds` section below.

This keeps the pipeline transparent, reproducible, and easy to audit.

## Entry Format (Template)

- **[YYYY-MM-DD]** (Status) Short title
    - **Files:** `<PathToScript.py>`
    - **Description:** One-sentence summary of the problem or planned change.
    - **Details / Steps to reproduce:** (Optional) Steps, error trace, or short command.
    - **Fix / Notes:** (For Fixed items) Brief note about the fix, PR/commit hash, or link.

---

## Open / Upcoming

| Date  | Status | Title                       | Files | Description                                               | Details / Steps to reproduce | Proposed fix / Notes |
|-------|--------|-----------------------------|-------|-----------------------------------------------------------|------------------------------|----------------------|
| *TBD* | Open   | *No open issues currently.* | *N/A* | *The pipeline is up to date with the 2026-12-07 release.* | *N/A*                        | *N/A*                |

---

## Fixed

| Date         | Title                                       | Files                                        | Fix / Notes                                                                                                                                                                                                                                          | Commit / PR            |
|--------------|---------------------------------------------|----------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------|
| *2026-12-04* | *Persistent DataLoader worker cleanup*      | *All pipeline-consuming phases*              | *An explicit `Shutdown()` method was added to `PyTorchFolderBasedDataPipeline` and every consuming phase calls it after the final loader use, eliminating the `RuntimeError: can't create new thread at interpreter shutdown` traceback on Windows.* | *CHANGELOG 2026-12-04* |
| *2026-12-04* | *Main-pipeline shutdown guard*              | *`Phase1_PyTorchPretrainedViTPipeline.py`*   | *The final `pipeline.Shutdown()` call referenced a loop-local variable that is undefined when the experiment grid is empty or every run fails; a dedicated variable now tracks the last created pipeline.*                                           | *CHANGELOG 2026-12-04* |
| *2026-12-04* | *Phase 16 latency and GFLOPs validation*    | *`Phase16_AccuracyEfficiencyParetoFront.py`* | *Invalid latency results now trigger a synchronized local re-measurement and the inference cost is recounted with the attention-aware PyTorch flop counter.*                                                                                         | *CHANGELOG 2026-12-02* |
| *2026-12-04* | *Phase 12 single-seed confidence intervals* | *`Phase12_AblationEffectDecomposition.py`*   | *Single-seed comparisons retain their mean delta but are reported without a bootstrap confidence interval and are never flagged as significant; a `CIEstimable` column was added to `AblationComparisons.csv`.*                                      | *CHANGELOG 2026-12-02* |
| *2026-12-07* | *Documentation governance surface*          | *Repository root, `docs/`*                   | *Added the ReadTheDocs documentation, the GitHub Pages project site, the funding configuration, and the full governance file set; malformed portfolio links in `README.md` and `ATTRIBUTION.md` were corrected.*                                     | *CHANGELOG 2026-12-07* |

---

## Known Issues / Workarounds

| Issue                                                     | Files                                      | Symptoms                                                                                               | Workaround                                                                                                                           |
|-----------------------------------------------------------|--------------------------------------------|--------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| **Windows DataLoader thread shutdown (legacy releases)**  | All pipeline-consuming phases              | `RuntimeError: can't create new thread at interpreter shutdown` at the end of a run on older releases. | Update to the 2026-12-04 release or newer; the phases now call `Shutdown()` after the final loader use.                              |
| **Zero or odd GFLOPs/latency readings (legacy releases)** | `Phase16_AccuracyEfficiencyParetoFront.py` | Impossible efficiency values (for example, zero latency on SwinTransformerV2).                         | The current release re-measures and recounts automatically; see the CHANGELOG 2026-12-02 entry for details.                          |
| **`PlotMetrics` type errors (legacy releases)**           | `Phase10_ThresholdOptimizationAnalysis.py` | `TypeError: string indices must be integers` skipping histogram, boxplot, violin, and raincloud plots. | Fixed in the 2026-12-02 release; the phase now passes the canonical record format.                                                   |
| **CLIP install through pip cache issues**                 | Environment setup                          | `git+https://github.com/openai/CLIP.git` fails to resolve behind a corporate proxy.                    | Install with `pip install git+https://github.com/openai/CLIP.git --no-cache-dir` or clone and install locally.                       |
| **Pretrained weight downloads on locked-down networks**   | Phase 1, Alt Phase 1                       | Weight download timeouts from the `timm`/PyTorch hubs.                                                 | Point `TORCH_HOME`/`HF_HOME` at a writable cache (see `.env.example`), pre-download on a connected machine, and copy the cache over. |
| **CUDA out-of-memory on large `ImageSize`**               | `Phase1_PyTorchPretrainedViTPipeline.py`   | `CUDA out of memory` during training on consumer GPUs.                                                 | Lower `BatchSize`, enable the shipped AMP (`UseAmp: true`), or raise `AccumulationSteps` to simulate larger batches.                 |

---

## Contribution & Reporting Guidelines

- **Found a bug?** Open a GitHub Issue with the *Pipeline issue* template — the phase
  script name, the exact command line, the relevant part of `config.pytorch.yaml` (with
  dataset paths removed), the full traceback, and the environment (Python, PyTorch, and
  CUDA versions). Tag the maintainer (`@hossambalaha`).
- **Found a documentation inaccuracy?** Open a GitHub Issue with the *Documentation
  report* template.
- **Proposing an improvement?** If you provide a Pull Request, reference the Issue and
  include the proposed `UPDATES.md` entry in the PR description. The maintainer will
  review, approve, and officially log the entry before merging.
- **Dataset issues:** The repository ships no datasets by design — point `DataDir` at
  your own folder-based dataset (see the README's Dataset Organization section).

---

*Last updated: Dec 7, 2026*
*Maintainer: Hossam Magdy Balaha*
