# Changelog

All notable changes to this project are documented in this file. The format follows a simplified
[Keep a Changelog](https://keepachangelog.com/) convention: newest entries first, one section per release.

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