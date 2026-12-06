# Changelog

All notable changes to this project are documented in this file. The format follows a simplified
[Keep a Changelog](https://keepachangelog.com/) convention: newest entries first, one section per release.

## [2026-12-07] - Documentation Governance Release: ReadTheDocs, GitHub Pages, and Funding

This release adds the complete documentation and repository-governance surface: the ReadTheDocs handbook, the
GitHub Pages project site, the funding configuration, and the full governance file set - so a new researcher can
go from the repository to a guided installation and back without reading the README end to end.

### Added

- **ReadTheDocs Documentation (`docs/`)**:
    - The documentation set is built with Sphinx + MyST + Furo from the repository's own `docs/` directory (wired
      through `.readthedocs.yaml`, pinned by `docs/requirements.txt`): `index.md` (the landing page with
      the documentation map and quick facts), `getting-started.md` (environment, dataset layouts, first run,
      verification, troubleshooting), and `phases.md` (the complete phase inventory: every script's role, inputs,
      outputs, and configuration section).
    - `docs/conf.py` reads the release version from `CITATION.cff` as the single source of truth, so the rendered
      pages can never drift from the shipped release.
- **GitHub Pages Project Site (`docs/index.html`)**:
    - A static landing page (no build step, no tracking) with the pipeline overview, the phase guide, the author
      profile, the featured-projects promotion, the citation block, and the support section.
    - `docs/robots.txt` and `docs/sitemap.xml` ship the SEO surface; `docs/.nojekyll` protects the artifact for
      branch-based serving.
- **Continuous Integration (`.github/workflows/ci.yml`)**:
    - Byte-compiles every phase script across a Python 3.10 / 3.12 / 3.14 matrix, validates `config.pytorch.yaml`
      with `scripts/VerifyConfig.py`, and validates the governance surface with `.github/scripts/CheckRepo.py`.
    - The phase scripts themselves stay unexecuted in CI by design (GPU-bound training runs).
- **Release Workflow (`.github/workflows/release.yml`)**:
    - Tag-gated releases (`v*`) that verify the tag against the `CITATION.cff` version, package the pipeline
      archive with a SHA-256 checksum, and publish the GitHub release; `tools/PackageRelease.py` mirrors the
      packaging locally.
- **GitHub Pages Workflow (`.github/workflows/gh-pages.yml`)**:
    - Publishes `docs/` on every push to `main` that touches it, validating the site bundle (entrypoint, referenced
      assets, SEO files) before the artifact uploads.
- **Repository Automation & Tooling**:
    - `scripts/VerifyConfig.py`: the pre-run configuration validator (essential keys, types, placeholder paths,
      smoke-test defaults, recognized optional sections).
    - `.github/scripts/CheckRepo.py`: the governance-surface checker (required files, YAML parses, no bytecode, no
      placeholders).
    - `tools/RunLintBudget.py` with `.lint-warning-budget`: the lint ratchet (baseline 71 warnings, 0 errors - the
      star-import notices and pre-existing unused locals documented in the budget file; errors always fail, zero new
      warnings allowed).
    - `agents/` preserved with `.gitkeep` for agent-workspace isolation.
- **Bot & Funding Configuration (`.github/`)**:
    - `FUNDING.yml` (Buy Me A Coffee), `dependabot.yml` (GitHub Actions pins, weekly, maintainer-routed), and the
      issue templates (`pipeline-issue.yml`, `documentation-report.yml`, `config.yml` with the security-contact
      routing).
- **Governance Files**:
    - `UPDATES.md` (the known-issues, workarounds, and fixes tracker with the single-writer policy),
      `IP_NOTICE.md` (the ideas-protection notice matching the Academic and Non-Commercial license),
      `.env.example` (the no-secrets environment template), and `robots.txt`.

### Changed

- **`README.md`**:
    - Added the ReadTheDocs, GitHub Pages, and Buy Me A Coffee badges; the Documentation, Featured Projects, and
      Support This Work sections; the known-issues link; and the Phase 17 analysis subsection.
    - Repaired the malformed portfolio links in the Author Information and Contact sections and the dangling
      Table-of-Contents anchors for the Phase 10-16 sections.
- **`CITATION.cff`**: added the repository URLs, the ORCiD identifier, and the release-notes header; the version
  and date-released now follow the release notes (`2026-12-07`) exactly.
- **Lint Debt (`Phase17_OrdinalAgreementAnalysis.py`)**: removed the unused operating-system import flagged by the
  new lint ratchet (verified with `py_compile`; zero functional change).
- **`.gitignore`**: now ignores every `.env*` variant while keeping `.env.example` tracked, plus the local
  release artifacts and the ReadTheDocs build output.
- **`ARCHITECTURE.md`**: the phase inventory now includes Phase 17 and the repository file inventory reflects the
  new documentation and automation surface.
- **`Commands.md`**: added the documentation build, configuration validation, and release packaging commands.
- **`ATTRIBUTION.md`**: repaired the malformed upstream links and credited the Sphinx/Furo/MyST documentation
  toolchain and the project site surface.

## [2026-12-04] - Ordinal Agreement Phase, Stratified Robustness Sampling, and Mixup Transparency

This release adds a task-agnostic ordinal agreement analysis phase, an optional seeded stratified
random subset mode to the robustness analysis, and makes the Mixup-loss interaction explicit in the
configuration template and the run logs - so the pipeline reports ordinal-aware agreement for any
ordered class set, samples robustness subsets as probability samples when requested, and never lets a
configured-but-unused criterion pass silently again.

### Added

- **Ordinal Agreement Analysis (`Phase17_OrdinalAgreementAnalysis.py`)**:
    - New analysis phase that reads every exported confusion matrix of the experiment grid and computes the
      quadratic weighted kappa, the linear weighted kappa, and the unweighted Cohen kappa per run, aggregates
      them per experiment across the runs, and reports the ordinal error-distance profile (the share of
      misclassifications at each ordinal distance and the mean absolute error distance) plus the per-class
      ordinal drift (net upward/downward leakage shares).
    - Optional percentile bootstrap confidence intervals on every kappa (multinomial resampling of the
      confusion-matrix cells, `BootstrapSamples`/`BootstrapSeed`/`BootstrapConfidence` keys).
    - Fully task-agnostic: the class order is inferred from the confusion-matrix headers or supplied
      explicitly through `OrdinalAgreement.ClassNames`; any dataset with an ordered class set works, and
      degenerate matrices are reported as not estimable instead of raising.
    - Artifacts: `OrdinalAgreementAnalysis/OrdinalAgreementRecords.json`, `OrdinalAgreementSummary.json`,
      `OrdinalAgreementPerRun.csv`, and `OrdinalAgreementPerExperiment.csv`.
- **Stratified Random Subset Mode for the Robustness Analysis (`Robustness.SamplingMode`)**:
    - `Robustness.SamplingMode: "stratified"` stages a class-balanced, seeded random subset of the evaluated
      split before the perturbation battery (a probability sample of the split) instead of the previous
      deterministic first-files-per-class selection; the staged tree uses symlinks with a copy fallback and
      a persisted `StratifiedSubsetManifest.json` records every selected file for auditability.
    - `Robustness.SamplingSeed` controls the draw; the default mode `"enumerated"` keeps the exact previous
      behavior, so existing configurations are unaffected.

### Changed

- **Mixup-Criterion Transparency (`Phase1_PyTorchPretrainedViTPipeline.py`)**:
    - When `UseMixup` is enabled together with a non-CrossEntropy loss function, the experiment log now
      prints an explicit note that every batch carries soft mixed targets, the trainer applies the
      soft-target Mixup objective, and the configured criterion is not exercised by any batch.
- **Configuration Template (`config.pytorch.yaml`)**:
    - The default `LossFunction` is now `CrossEntropy` (was `Focal`), and the `LossFunction` and `UseMixup`
      blocks document their interaction: with Mixup enabled, the selected loss function is not exercised.
      This removes a misleading default that made recorded runs appear Focal-trained when the effective
      objective was the soft-target Mixup loss.

## [2026-12-04] - Dataset Split Configuration, Domain-Neutral Wording, and a Shutdown Guard

This release makes the automatic dataset split fully configuration-driven, removes the last dataset-domain-specific
wording from the codebase, and fixes a latent shutdown crash in the main pipeline - keeping the pipeline equally usable
for any image-classification dataset and project without adding any new phase.

### Added

- **Dataset Split Configuration (`DataSplit` section)**:
    - `DataSplit.Ratio` and `DataSplit.Seed` in `config.pytorch.yaml` now control the automatic train/validation/test
      split (defaults: `[0.8, 0.1, 0.1]` and `1337`, exactly the previously hardcoded values).
    - The settings are threaded through `Phase1_PyTorchPretrainedViTPipeline.py` (`PyTorchFolderBasedDataPipeline` and
      `RunCompletePipeline`) and through the shared protocol of `AltPhase1_ModelZooIndividualExperiments.py`, so the
      main grid and the model-zoo study always split identically.
    - The section is ignored whenever the dataset already provides `train`/`val`/`test` folders, and the whole section
      can be omitted to keep the defaults.

### Changed

- **Domain-Neutral Wording**:
    - Generalized the one remaining HER2-specific docstring of the zoo precision-recall plotting helper to refer to
      "the underrepresented classes" instead of a specific dataset.
    - Renamed two histopathology-specific inline comments of the main pipeline ("histopathology invariance",
      "imbalanced histopathology data") to domain-neutral phrasing ("domain-invariant augmentation", "imbalanced class
      distributions"); behavior is untouched.

### Fixed

- **Main-Pipeline Shutdown Guard (`Phase1_PyTorchPretrainedViTPipeline.py`)**:
    - The final `pipeline.Shutdown()` call referenced a loop-local variable that is undefined whenever the experiment
      grid is empty or every run fails; it now tracks the last created pipeline in a dedicated variable and shuts it
      down only when one exists, removing the latent `NameError`.

### Documentation

- **README.md**:
    - Documented the new `DataSplit` section in the Dataset Organization section and the Key Configuration Parameters
      list.
    - Corrected the Phase3A/Phase3B usage instructions: both XAI scripts are configuration-driven through
      `config.pytorch.yaml` (no variables need to be edited inside the scripts), matching the actual code.

## [2026-12-03] - Ablation Forest Plot Readability and Layout Enhancements

This release significantly improves the readability, compactness, and layout of the ablation effect forest plots
generated by the analysis pipeline, specifically targeting long context strings, overlapping annotations, and excessive
vertical height in large comparison sets.

### Changed

- **Ablation Forest Plot Layout (`PlotEffectForest`)**:
    - Replaced the single-axis layout with a dual-axis `gridspec` configuration, moving effect size annotations to a
      dedicated, invisible right-hand column to completely prevent overlap with confidence interval whiskers.
    - Condensed the per-row figure height from `0.42` to `0.26` inches, significantly reducing the overall vertical
      footprint of large forests (e.g., the 30-row ModelName comparison).
    - Applied dynamic text wrapping (`textwrap`) to y-axis tick labels, plot titles, and footnotes to prevent horizontal
      overflow and ensure clean rendering in exported PDF/PNG files.
- **Tick Label Notation**:
    - Simplified matched comparison labels from verbose key-value formats (e.g.,
      `[OptimizerName=AdamW | BatchSize=64 | LossFunction=Focal]`) to a compact, slash-separated value format (e.g.,
      `/ AdamW / 64 / Focal`).
    - Added a dagger (`†`) to the y-axis label with a corresponding wrapped footnote at the bottom of the figure
      explaining the compact notation and the order of the matched context factors.
- **Code Style Compliance**:
    - Enforced strict internal coding standards within the plotting utility: `camelCase` for variables, `CamelCase` for
      functions and dictionary keys, double quotes for all strings, explicit parentheses in `if` statements, and
      comprehensive inline comments ending with periods.

### Fixed

- **Annotation Clipping**: Resolved issues where long effect size annotations (especially those containing full
  confidence intervals) would overlap with the forest plot area or get clipped at the figure boundaries by anchoring
  them to the detached right-hand axis with `clip_on=False`.
- **Figure Margins**: Adjusted `tight_layout(rect=[0, 0.06, 1, 1])` to reliably reserve vertical space for the newly
  added explanatory footnote, preventing it from being cut off during `SaveMatplotlibFigure` export.

## [2026-12-02] - Major Analysis Phases Expansion, Public Release Metadata, and Stability Fixes

This release introduces the complete numbered analysis sequence (Phases 10–16), renames architecture-selection studies
to an `AltPhase` prefix, ships all public-release metadata, and resolves critical stability and output-correction issues
across the data pipeline and analysis phases.

### Added

- **New Analysis Phases (10–16)**:
    - `Phase10_ThresholdOptimizationAnalysis.py`: Post-hoc decision-threshold analysis with coordinate-ascent search,
      baseline comparisons, and statistical plots.
    - `Phase11_MisclassificationStabilityAnalysis.py`: Failure analysis across seed runs, including per-class error
      rates, confusion matrices, confidence behavior, and cross-seed error stability.
    - `Phase12_AblationEffectDecomposition.py`: Matched-pair factor analysis of the experiment grid with bootstrapped
      confidence intervals for mean marginal effects.
    - `Phase13_UncertaintyDecompositionAnalysis.py`: Deep-ensemble uncertainty decomposition (aleatoric vs. epistemic
      components) with per-class profiles and uncertainty landscape figures.
    - `Phase14_DatasetCartographyLabelNoise.py`: Dataset-quality audit mapping samples to cartography planes and
      exporting label noise candidates for manual review.
    - `Phase15_SelectivePredictionRiskCoverage.py`: Selective-prediction analysis generating risk-coverage curves,
      AURC/E-AURC metrics, and per-class retention profiles.
    - `Phase16_AccuracyEfficiencyParetoFront.py`: Accuracy-efficiency Pareto front resolution, efficiency-ratio
      rankings, and trade-off figures.
- **Alternative Studies Renaming**:
    - `AltPhase1_ModelZooIndividualExperiments.py` (formerly Phase 10) and `AltPhase2_TopKFusionStudy.py` (formerly
      Phase 11) to clearly separate training studies from the numbered analysis sequence.
- **Public-Release Metadata & Community Files**:
    - `LICENSE` (Academic and Non-Commercial terms), `CITATION.cff` (CFF 1.2.0), `CONTRIBUTING.md`,
      `CODE_OF_CONDUCT.md`, `SECURITY.md`, `ATTRIBUTION.md`, `DISCLAIMER.md`, and `requirements.txt`.
- **Configuration Enhancements (`config.pytorch.yaml`)**:
    - Added optional sections: `AblationEffect`, `UncertaintyDecomposition`, `DatasetCartography`,
      `SelectivePrediction`, `EfficiencyPareto`, `ThresholdAnalysis`, `ErrorStability`, and `Robustness`.
    - Added `Fusion.ZooFolder` key to replace the required `--zooFolder` CLI argument.

### Changed

- **Command-Line Contracts**: Alternative studies (`AltPhase1` and `AltPhase2`) now strictly match the numbered phases,
  reading all settings (models, seeds, top-K, mechanisms) from `config.pytorch.yaml` via the optional `--config` flag.
- **Documentation Overhaul**:
    - `README.md` and `Commands.md` updated to document the new phase layout, configuration-driven commands, and output
      structures.
    - `ARCHITECTURE.md` updated with a full phase inventory, artifact flow map, and repository file inventory (no longer
      describing metadata as absent).
- **Configuration Sanitization**: Example `DataDir` and `OutputDir` paths in `config.pytorch.yaml` are now neutral,
  repository-relative placeholders (`Dataset` and `Results/Exp-`) instead of machine-specific absolute paths.

### Fixed

- **Persistent DataLoader Worker Cleanup**: Added an explicit `Shutdown()` method to `PyTorchFolderBasedDataPipeline`.
  All pipeline-consuming phases now call this after their final loader use, eliminating the "RuntimeError: can't create
  new thread at interpreter shutdown" traceback on Windows.
- **Phase 12 Confidence Intervals**: Single-seed comparisons now retain their mean delta but are reported without a
  bootstrap confidence interval and are never flagged as significant, preventing degenerate intervals (`CI=[x, x]`) from
  earning misleading significance stars. Added `CIEstimable` column to `AblationComparisons.csv`.
- **Phase 16 Latency and GFLOPs Validation**: Invalid latency results (e.g., zero latency on SwinTransformerV2) now
  trigger a synchronized local re-measurement. Inference cost is recounted using the attention-aware PyTorch flop
  counter to restore literature-scale GFLOPs, with raw HMB values preserved in dedicated columns.
- **Phase 10 Statistical Plots**: Fixed `HMB.StatisticalAnalysisHelper.PlotMetrics` to pass the canonical record format,
  resolving the `TypeError: string indices must be integers` that previously skipped histogram, boxplot, violin, and
  raincloud plot generation.
- **Real Class Names Resolution**: Phases 10 and 11 now resolve and use actual dataset class names (from `DataDir/train`
  or flat layout) in all figures, tables, and console summaries, replacing generic `Class-0`/`Class-1` fallbacks.

### Verification

- `python -m py_compile` across all phase files (Phase 1–16, AltPhase 1–2, and alternative Phase 5): **0 failures**.
- Functional end-to-end smoke tests on synthetic experiment grids: Phases 10–16 produce all expected artifacts, render
  plots correctly, and handle single-seed/zero-latency edge cases as designed.
- `config.pytorch.yaml` successfully parses with all new sections and updated banners.

### Migration Notes

- **Command Updates**:
    - `python Phase10_ModelZooIndividualExperiments.py` → `python AltPhase1_ModelZooIndividualExperiments.py`
    - `python Phase11_TopKFusionStudy.py --zooFolder "..."` → `python AltPhase2_TopKFusionStudy.py` (set
      `Fusion.ZooFolder` in config, or let it auto-discover the newest folder).
- **Data Alignment**: Prediction-level phases (13, 14, 15, and stability sections of 11) require seed runs to share an
  identically aligned test set (guaranteed by the standard folder-based dataset layout).
- **Phase 16 Requirements**: Requires the computation device and dataset directory of the main pipeline to be set in the
  configuration.

---

## [2026-12-01] - Phases-Only Codebase Consolidation

The project architecture was streamlined so that numbered phase scripts are the sole entry points. The standalone study
scripts and the `src/` engine package were folded directly into the phase files.

### Added

- **`Phase10_ModelZooIndividualExperiments.py`** and **`Phase11_TopKFusionStudy.py`**: Fully self-contained
  implementations of the model-zoo and top-K fusion studies, embedding all necessary engines, statistical routines, and
  visualization logic.
- **Configuration-Driven Robustness**: `Phase5_RobustnessPerturbationAnalysis` now supports an optional `Robustness`
  section in `config.pytorch.yaml` and persists a `RobustnessRunConfig.json` provenance echo.

### Changed

- **Codebase Structure**: All verified function bodies from `src/` were ported verbatim into the phase files (with
  intra-project imports updated), ensuring identical artifacts, folder layouts, and configuration contracts without
  requiring a `src/` directory.
- **Documentation**: `README.md` and `Commands.md` rewritten to reflect the phases-only layout and remove `src/`
  references.

### Removed

- The `src/` package, `ModelZooIndividualExperiments.py`, `TopKFusionStudy.py`, `DraftCodes.py`, and obsolete `agents/`/
  `tools/` documentation references.

### Verification

- `python -m py_compile` and `pyflakes` across all phase files: **0 failures, 0 undefined names**.
- Stubbed import smoke tests confirm clean imports and valid fused probability matrix generation.

---

## [2026-11-27] - Initial Model-Zoo + Top-K Fusion Merge

- First integration of the model-zoo individual experiments, top-K selection, six fusion mechanisms, resource
  monitoring, and statistical validation into the general vision architecture codebase.
