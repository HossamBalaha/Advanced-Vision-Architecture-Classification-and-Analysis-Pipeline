# Advanced Vision Architecture Classification and Analysis Pipeline - Architecture

This document maps the architecture of the Advanced Vision Architecture Classification and Analysis Pipeline:
the design principles every phase follows, the inventory of
the phase scripts, the artifact flow between them, the configuration model, and the repository file layout. The
execution sequence itself lives in `Commands.md`, and the per-phase behavior details live on the ReadTheDocs phase pages
(one dedicated page per phase) with `README.md` as the entry inventory.

## Design Principles

1. **One phase, one standalone script.** The pipeline is a flat sequence of numbered phase scripts
   (`Phase<N>_<Name>.py`) plus two alternative studies (`AltPhase1_...py`, `AltPhase2_...py`). There is no shared
   `src/` package: every phase is self-contained and runs directly with `python <Phase>.py`.
2. **A single configuration source.** Every phase reads the same `config.pytorch.yaml` through the single optional
   `--config` argument (its default). Pure-`argparse` interfaces are not used. Training keys live at the top level;
   every analysis phase owns one optional yaml section whose keys all carry sensible defaults, so any section can
   be omitted entirely.
3. **Chaining through experiment artifacts.** Later phases never guess their inputs: the training grid writes the
   experiment folders, the aggregation pair builds `RawResults.csv`, and every analysis phase resolves its
   reference experiment (or its model grid) from `RawResults.csv` before touching the per-seed prediction tables.
4. **Shared helpers over re-implementation.** Plotting, figure export, statistics, efficiency profiling, and model
   building go through the HMB helpers (`HMB.PlotsHelper`, `HMB.StatisticalAnalysisHelper`,
   `HMB.Examples.ModelsInferenceEfficiencyProfiling`, `HMB.PyTorchClassificationModelsZoo`) with local fallbacks
   whenever a helper returns an invalid measurement (see Phase16).
5. **Real class names everywhere.** The prediction-level phases resolve the real class names from the dataset
   directories (`DataDir/train`, or the flat layout, in alphabetical order - the identical mapping the data
   pipeline uses) and use them in every figure, table, and console line; the generic `Class-<i>` naming only
   remains as the fallback when the dataset directory is unreachable or its class count mismatches.
6. **Code style.** `camelCase` variables, `CamelCase` functions/classes/dictionary keys, double-quoted strings,
   parenthesized `if` statements, and a comment ending with a period above every logical statement.

## Phase Inventory

| Phase | File                                              | Role                                                                                                                                 | Reads                                           | Writes (output folder)                                                                      |
|-------|---------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------|---------------------------------------------------------------------------------------------|
| 1     | `Phase1_PyTorchPretrainedViTPipeline.py`          | The training grid (model x optimizer x loss x seed) with checkpoints, curves, AMP/EMA/MixUp, and the per-split interpretation bundle | `config.pytorch.yaml`, dataset                  | `Exp-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>/` experiment folders                       |
| 2A    | `Phase2A_CollectIndividualExperimentsResults.py`  | Collect the per-experiment metrics into split CSVs                                                                                   | experiment folders                              | `ValResults.csv`, `TestResults.csv` (results root)                                          |
| 2B    | `Phase2B_CollectMultiTrialsExperimentsResults.py` | Aggregate the multi-seed runs and parse the experiment names into factor columns                                                     | experiment folders                              | `RawResults.csv`, `AggregatedResultsSummary.csv` (results root)                             |
| 3A    | `Phase3A_PyTorchPretrainedViTXAI.py`              | XAI interpretations (Grad-CAM, RISE, Integrated Gradients) of the best run                                                           | `RawResults.csv`, `FinalModel.pt`, dataset      | `<Exp>/<Seed>/XAI_Results`                                                                  |
| 3B    | `Phase3B_AdvancedXAIOnDataset.py`                 | The advanced XAI pass over the dataset samples                                                                                       | `RawResults.csv`, `FinalModel.pt`, dataset      | `<Exp>/<Seed>/XAI_Results_Advanced`                                                         |
| 4     | `Phase4_ModelCalibrationAnalysis.py`              | Calibration analysis of the best run (ECE, reliability diagrams)                                                                     | `RawResults.csv`, detailed predictions          | `<Exp>/<Seed>/Calibration`                                                                  |
| 5     | `Phase5_RobustnessPerturbationAnalysis.py`        | Perturbation robustness sweep of the best run                                                                                        | `RawResults.csv`, `FinalModel.pt`, dataset      | `<Exp>/<Seed>/Robustness`                                                                   |
| 6     | `Phase6_RepresentationLearningEmbeddings.py`      | Latent embeddings with t-SNE/UMAP and clustering                                                                                     | `RawResults.csv`, `FinalModel.pt`, dataset      | `<Exp>/<Seed>/Robustness` (legacy shared folder; `tSNE_Analysis/`, `UMAP_Analysis/` inside) |
| 7     | `Phase7_MinorityClassPrecisionRecallCurves.py`    | Per-class precision-recall curves of the best run                                                                                    | `RawResults.csv`, detailed predictions          | `<Exp>/<Seed>/PRC_Analysis`                                                                 |
| 8     | `Phase8_CrossExperimentStatisticalAnalysis.py`    | Cross-experiment statistics with paired bootstrap tests                                                                              | `RawResults.csv`, detailed predictions          | `<Exp>/StatisticalAnalysis`                                                                 |
| 9     | `Phase9_InferenceEfficiencyProfiling.py`          | Efficiency profiling of every model (parameters, latency, GFLOPs, memory)                                                            | `RawResults.csv`, dataset                       | `InferenceEfficiencyProfiling` (results root)                                               |
| 10    | `Phase10_ThresholdOptimizationAnalysis.py`        | Per-class decision-threshold tuning with the canonical HMB `PlotMetrics` records                                                     | `RawResults.csv`, Val/Test detailed predictions | `<Exp>/ThresholdAnalysis`                                                                   |
| 11    | `Phase11_MisclassificationStabilityAnalysis.py`   | Failure structure: error rates, confusion, confidence, cross-seed stability                                                          | `RawResults.csv`, detailed predictions          | `<Exp>/ErrorStabilityAnalysis`                                                              |
| 12    | `Phase12_AblationEffectDecomposition.py`          | Matched-pair factor decomposition of the experiment grid (bootstrap CI per comparison; single-seed comparisons stay CI-less)         | `RawResults.csv`                                | `AblationEffectAnalysis` (results root)                                                     |
| 13    | `Phase13_UncertaintyDecompositionAnalysis.py`     | Deep-ensemble aleatoric/epistemic decomposition of the reference experiment                                                          | `RawResults.csv`, detailed predictions          | `<Exp>/UncertaintyDecomposition`                                                            |
| 14    | `Phase14_DatasetCartographyLabelNoise.py`         | Cartography plane, learnability regions, and the label-noise audit                                                                   | `RawResults.csv`, detailed predictions          | `<Exp>/DatasetCartography`                                                                  |
| 15    | `Phase15_SelectivePredictionRiskCoverage.py`      | Risk-coverage curves, AURC/E-AURC, coverage at target accuracy                                                                       | `RawResults.csv`, detailed predictions          | `<Exp>/SelectivePrediction`                                                                 |
| 16    | `Phase16_AccuracyEfficiencyParetoFront.py`        | Cross-model accuracy-vs-efficiency Pareto fronts (validated latency, recounted GFLOPs)                                               | `RawResults.csv`, dataset                       | `AccuracyEfficiencyPareto` (results root)                                                   |
| 17    | `Phase17_OrdinalAgreementAnalysis.py`             | Ordinal agreement of every exported confusion matrix (weighted kappa family, error-distance profile, per-class drift)                | `RawResults.csv`, confusion matrices            | `OrdinalAgreementAnalysis` (results root)                                                   |
| Alt 1 | `AltPhase1_ModelZooIndividualExperiments.py`      | The alternative model-zoo study: every architecture as its own complete experiment, ranked with McNemar tests                        | `config.pytorch.yaml`, dataset                  | `ViT-ModelZoo_<Timestamp>/` study folders                                                   |
| Alt 2 | `AltPhase2_TopKFusionStudy.py`                    | The alternative top-K fusion study (soft/hard voting, geometric, Borda, stacking, SE-attention)                                      | zoo study folders                               | `ViT-ModelZoo-Fusion_<Timestamp>/` study folders                                            |

The numbered sequence is the main line: Phase1 trains, Phase2A/2B aggregate, Phase3 to Phase16 analyze, and the
two Alt phases stand outside the numbering as the alternative track. Modifications to an established phase ship
as `_Alt` files for side-by-side trial (for example `PhaseX_YYYYYY_Alt.py`) before a replacement is adopted.

## Artifact Flow

```text
config.pytorch.yaml
        |
        v
Phase1 (training grid) ---> Exp-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>/
        |                      checkpoints, curves, metrics JSON,
        |                      <Split>DetailedPredictions.csv, interpretation bundle
        v
Phase2A ----> ValResults.csv / TestResults.csv (results root)
Phase2B ----> RawResults.csv  (ExperimentName, RunName, SplitName, ModelName,
                               OptimizerName, BatchSize, LossFunction, metrics)
        |
        +--> per-seed <Split>DetailedPredictions.csv --+--> Phase10 (threshold tuning)
        |                                               +--> Phase11 (error stability)
        |                                               +--> Phase13 (uncertainty split)
        |                                               +--> Phase14 (cartography)
        |                                               +--> Phase15 (risk-coverage)
        |
        +--> best-run checkpoint (FinalModel.pt) ------+--> Phase3A / Phase3B (XAI)
        |                                               +--> Phase4 (calibration)
        |                                               +--> Phase5 (robustness)
        |                                               +--> Phase6 (embeddings)
        |                                               +--> Phase7 (PR curves)
        |
        +--> per-experiment seed folders --------------> Phase8 (cross statistics)
        |
        +--> model grid + dataset ---------------------+--> Phase9 (efficiency profiling)
        |                                               +--> Phase16 (Pareto fronts, reuses the
        |                                                    Phase9 protocol with validation guards)
        |
        +--> whole factor grid -------------------------> Phase12 (ablation decomposition)

AltPhase1 (model zoo) ---> ViT-ModelZoo_<Timestamp>/ --> AltPhase2 (fusion study)
```

Each analysis phase writes its own output folder (never into another phase's folder), closes with a `<...>Summary.json`
aggregate, and prints the resolved inputs before computing so every run is reproducible from the config alone.

## Configuration Model

`config.pytorch.yaml` is the single source of truth:

- **Training keys (top level):** `DataDir`, `OutputDir`, `ModelName`, `Optimizer`, `LossFunction`, `LearningRate`,
  `Scheduler`, `ImageSize`, `BatchSize`, `NumEpochs`, `Patience`, `UseAmp`, `UseEma`, `UseMixup`, `Seeds`, `Device`,
  and the pipeline control keys.
- **Shared analysis keys:** `TargetSplit`, `StatMetric`, `MaxImagesPerClass`, `SpecificCheckpointPath`, and the
  `CrossStat*` bootstrap keys shared by the statistical phases.
- **One optional section per analysis phase:** `Robustness`, `ThresholdAnalysis`, `ErrorStability`,
  `AblationEffect`, `UncertaintyDecomposition`, `DatasetCartography`, `SelectivePrediction`, `EfficiencyPareto` -
  plus the alternative-study sections `Project`, `ModelZoo`, `Fusion`, `ResourceMonitoring`,
  `StatisticalValidation`, and `Visualization`. Every key of every section carries a default, so the sections can
  be omitted entirely.
- **Analysis-phase conventions:** the reference experiment (Phases 3 to 15) is the `StatMetric`-best record of the
  `TargetSplit`; the model grid (Phases 9, 12, 16) comes from the `ModelName` column of `RawResults.csv`; the class
  names come from the dataset directories.

## Repository Files

| File                        | Purpose                                                                                                                             |
|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `README.md`                 | The lean entry guide: setup, configuration highlights, execution sequence, feature inventory                                        |
| `Commands.md`               | The copy-pasteable terminal sequence covering the full lifecycle                                                                    |
| `ARCHITECTURE.md`           | This architecture map                                                                                                               |
| `CHANGELOG.md`              | The release history (newest first)                                                                                                  |
| `config.pytorch.yaml`       | The single configuration source                                                                                                     |
| `requirements.txt`          | The dependency list mirroring the README install commands                                                                           |
| `LICENSE`                   | The full Academic and Non-Commercial license terms                                                                                  |
| `CITATION.cff`              | The machine-readable citation metadata (GitHub's "Cite this repository")                                                            |
| `ATTRIBUTION.md`            | The author, third-party library, pretrained-weight, and dataset credits                                                             |
| `CONTRIBUTING.md`           | How to propose changes: conventions, documentation, verification                                                                    |
| `CODE_OF_CONDUCT.md`        | The community code of conduct (Contributor Covenant 2.1)                                                                            |
| `SECURITY.md`               | The security policy and the vulnerability reporting contact                                                                         |
| `DISCLAIMER.md`             | The research-use, medical, and data-privacy caveats                                                                                 |
| `Phase*.py`, `AltPhase*.py` | The research phase scripts (the research code; no `src/` package)                                                                   |
| `scripts/VerifyConfig.py`   | The pre-run configuration validator (essential keys, types, placeholders)                                                           |
| `tools/RunLintBudget.py`    | The lint ratchet enforcement against `.lint-warning-budget`                                                                         |
| `tools/PackageRelease.py`   | The local twin of the release workflow's archive packaging                                                                          |
| `.github/`                  | The workflows (CI, GitHub Pages, release), the bot configs, and the issue templates                                                 |
| `docs/`                     | The ReadTheDocs handbook sources (one page per phase + the configuration reference) and the GitHub Pages site (HTML, SEO files, QR) |
| `agents/`                   | The agent-workspace directory (outputs ignored; scripts preserved)                                                                  |
| `UPDATES.md`                | The known-issues, workarounds, and fixes tracker (single-writer policy)                                                             |
| `IP_NOTICE.md`              | The ideas-protection notice matching the license                                                                                    |
| `.env.example`              | The no-secrets environment template (every entry optional)                                                                          |
| `.readthedocs.yaml`         | The ReadTheDocs build wiring                                                                                                        |
| `.lint-warning-budget`      | The lint warning budget (the ratchet contract)                                                                                      |
| `robots.txt`                | The crawler policy for any hosting of the repository                                                                                |

Repository metadata and community files are part of the working copy: the `LICENSE` file states the full
Academic and Non-Commercial terms of the policy summarized in the README, `CITATION.cff` provides the citation
metadata rendered by GitHub's "Cite this repository" button, and the community files (`CONTRIBUTING.md`,
`CODE_OF_CONDUCT.md`, `SECURITY.md`, `ATTRIBUTION.md`, `DISCLAIMER.md`, `UPDATES.md`, `IP_NOTICE.md`) document the
contribution process, the conduct expectations, the security reporting, the credits, the usage caveats, the
known-issues tracking, and the ideas-protection boundary.

The documentation surface rides beside them: `docs/` holds both the ReadTheDocs handbook (built with Sphinx,
MyST, and Furo; wired by `.readthedocs.yaml`) and the GitHub Pages project site (validated and published by
`.github/workflows/gh-pages.yml`), `.github/workflows/ci.yml` runs the syntax/configuration/governance checks on
every push and pull request, `.github/workflows/release.yml` packages the tag-gated releases, and `.github/`
carries the Dependabot and funding configuration plus the issue intake templates.
