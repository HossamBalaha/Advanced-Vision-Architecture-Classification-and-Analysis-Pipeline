# Commands - Step-by-Step Execution Guide

This file is the copy-pasteable, step-by-step terminal sequence covering the full project lifecycle. Every command
runs from the repository root. The phases are the only scripts of the project (no `src/` or `utils/` directory is
needed), and all settings live in `config.pytorch.yaml` (the single source of truth): the main training grid, the
analysis grids, and the alternative model-zoo and fusion studies all read the same existing configuration keys, and
the `Robustness` / `ThresholdAnalysis` / `ErrorStability` / `AblationEffect` / `UncertaintyDecomposition` /
`DatasetCartography` / `SelectivePrediction` / `EfficiencyPareto` / `ModelZoo` / `Fusion` / `ResourceMonitoring` /
`StatisticalValidation` / `Visualization` sections only add the genuinely new knobs and optional overrides. Every
script below runs with a bare `python <script>.py` (the optional `--config` flag is the only command-line argument
any phase accepts).

## 1. Environment Setup

```bash
# Create and activate a virtual environment.
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install the core required libraries.
pip install numpy seaborn matplotlib scikit-learn pillow pyyaml split-folders tqdm torch torchvision torchaudio timm ftfy regex

# Install OpenAI CLIP directly from the official repository.
pip install git+https://github.com/openai/CLIP.git

# Install state-of-the-art optimizers for advanced Vision Transformer training.
pip install lion-pytorch prodigyopt schedulefree

# Install PennyLane for quantum machine learning and hybrid classical-quantum models.
pip install pennylane

# Install the HMB Helpers Package for Explainable AI (XAI), efficiency profiling,
# and advanced utility functions.
pip install "hmb-helpers[cv,pytorch]"

# Install the optional resource-monitoring sensors used by the model-zoo and
# fusion studies (CPU utilization/RAM via psutil, and GPU power draw via NVML).
pip install psutil nvidia-ml-py

# GPU users: install the CUDA build of PyTorch instead.
# See https://pytorch.org/get-started/locally/ for the exact command.
```

## 2. Dataset Preparation

```bash
# Place any folder-based image dataset under DataDir (see config.pytorch.yaml).
#
# Option A (recommended): a dataset already split into train/val/test:
#   <DataDir>/train/<ClassName>/*.png
#   <DataDir>/val/<ClassName>/*.png
#   <DataDir>/test/<ClassName>/*.png
#
# Option B: a flat class-folder layout; the pipeline auto-splits it (80/10/10):
#   <DataDir>/<ClassName>/*.png
```

## 3. Configure the Pipeline

```bash
# Edit the central configuration file.
#   DataDir / OutputDir       - dataset root and experiment output root.
#   ModelName / Optimizer / LossFunction / Seeds - the experiment grid; the
#                                model-zoo study inherits these same keys.
#   Robustness                - the optional robustness grid (perturbations,
#                                severity levels, max samples, split, dpi).
#   ThresholdAnalysis         - the optional threshold grid (tuning split,
#                                scale grid, ascent passes, bootstrap, dpi).
#   ErrorStability             - the optional failure-analysis knobs
#                                (confidence threshold, top confused pairs).
#   AblationEffect             - the optional ablation grid (studied factors,
#                                minimum shared seeds per confidence interval,
#                                bootstrap count and seed, dpi).
#   UncertaintyDecomposition   - the optional uncertainty knobs (top uncertain
#                                samples, dpi).
#   DatasetCartography         - the optional cartography knobs (region
#                                boundaries, candidate rules, bins, dpi).
#   SelectivePrediction        - the optional selective-prediction knobs
#                                (target accuracies, dpi).
#   EfficiencyPareto          - the optional Pareto dimensions, latency
#                                re-measurement iterations, GFLOPs recount
#                                switch, and dpi.
#   ModelZoo / Fusion          - the optional alternative-study overrides
#                                (models, seed, selection metric, top-K,
#                                mechanisms; Fusion.ZooFolder or the automatic
#                                discovery of the newest zoo study folder).
#   ResourceMonitoring         - timing, power, energy, and CO2 sampling settings.
#   StatisticalValidation     - bootstrap counts, confidence level, calibration bins.
#   Visualization             - figure DPI and format (720 DPI matches the pipeline).
```

## 4. Run the Main Training Grid

```bash
# Train every model x optimizer x loss x seed combination of the grid.
python Phase1_PyTorchPretrainedViTPipeline.py --config config.pytorch.yaml
```

## 5. Aggregate Multi-Seed Results

```bash
# Collect the validation and test metrics of every experiment folder.
python Phase2A_CollectIndividualExperimentsResults.py

# Aggregate the multi-trial results into mean +- standard deviation summaries.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

## 6. Run the Advanced Analyses (Optional)

```bash
# Explainable AI (Grad-CAM, RISE, Integrated Gradients).
python Phase3A_PyTorchPretrainedViTXAI.py
python Phase3B_AdvancedXAIOnDataset.py

# Inference efficiency, calibration, robustness, statistics,
# representation learning, and minority-class precision-recall curves.
python Phase4_ModelCalibrationAnalysis.py
python Phase5_RobustnessPerturbationAnalysis.py
python Phase6_RepresentationLearningEmbeddings.py
python Phase7_MinorityClassPrecisionRecallCurves.py
python Phase8_CrossExperimentStatisticalAnalysis.py
python Phase9_InferenceEfficiencyProfiling.py

# Per-class decision-threshold optimization (tuned on the validation split,
# evaluated on the target split with paired bootstrap improvements).
python Phase10_ThresholdOptimizationAnalysis.py

# Misclassification stability analysis (per-class error rates, top confused
# pairs, confidence behavior, and cross-seed error stability).
python Phase11_MisclassificationStabilityAnalysis.py

# Ablation effect decomposition (matched-pair factor effects of the grid with
# bootstrapped confidence intervals and forest plots).
python Phase12_AblationEffectDecomposition.py

# Uncertainty decomposition (the aleatoric versus epistemic split of the
# predictive uncertainty across the seed ensemble).
python Phase13_UncertaintyDecompositionAnalysis.py

# Dataset cartography and label-noise audit (learnability regions plus the
# confident consistent label-error candidates for manual review).
python Phase14_DatasetCartographyLabelNoise.py

# Selective prediction and risk-coverage analysis (AURC, E-AURC, the minimal
# coverage reaching every target accuracy, per-class retention).
python Phase15_SelectivePredictionRiskCoverage.py

# Accuracy-efficiency Pareto front (cross-model trade-off analysis continuing
# from the Phase9 profiling with the cross-seed accuracy error bars).
python Phase16_AccuracyEfficiencyParetoFront.py

# Ordinal agreement analysis (quadratic/linear/identity weighted kappa, the
# error-distance profile, and the per-class ordinal drift of every exported
# confusion matrix, with optional bootstrap intervals). Task-agnostic: works
# for any dataset whose classes carry a meaningful order.
python Phase17_OrdinalAgreementAnalysis.py
```

## 7. Run the Alternative Model-Zoo Individual Experiments

```bash
# Every architecture of the existing ModelName list runs as its own complete
# individual experiment under the identical shared protocol (no baseline roles;
# the seed and the protocol are inherited from the existing configuration keys),
# followed by the probability-derived ranking, the top-K selection, and the
# pairwise McNemar tests. Every setting comes from config.pytorch.yaml - the
# model list, the seed, the ranking metric, and the top-K live in the ModelZoo
# section (null/empty keys inherit the top-level configuration).
python AltPhase1_ModelZooIndividualExperiments.py
```

## 8. Run the Alternative Top-K Fusion Study

```bash
# Fuse the zoo's automatic top-K selection with the six mechanisms
# (SoftVoting, HardVoting, GeometricMean, RankBorda, Stacking, SEAttention).
# The source zoo folder comes from Fusion.ZooFolder, or - when left null - the
# newest ViT-ModelZoo_<Timestamp> study folder is discovered automatically, so
# the study runs directly after AltPhase1 without any command-line argument.
python AltPhase2_TopKFusionStudy.py
```

## 9. What Changed Since the Last Version

See [`CHANGELOG.md`](CHANGELOG.md) for the complete account. The current release (2026-12-07) adds the
documentation and repository-governance surface: the ReadTheDocs handbook, the GitHub Pages project site, the
funding configuration, the CI/release workflows, and the repository tooling (`scripts/VerifyConfig.py`,
`.github/scripts/CheckRepo.py`, `tools/RunLintBudget.py`, `tools/PackageRelease.py`). The 2026-12-04 releases
added the ordinal agreement phase (`Phase17_OrdinalAgreementAnalysis.py`), the seeded stratified robustness
sampling mode (`Robustness.SamplingMode`), the configuration-driven dataset split (`DataSplit`), and the
main-pipeline shutdown guard. The analysis sequence itself: the analysis sequence now continues after Phase11
with the five new analysis phases `Phase12_AblationEffectDecomposition.py`,
`Phase13_UncertaintyDecompositionAnalysis.py`, `Phase14_DatasetCartographyLabelNoise.py`,
`Phase15_SelectivePredictionRiskCoverage.py`, and `Phase16_AccuracyEfficiencyParetoFront.py` (each reading its
optional `AblationEffect` / `UncertaintyDecomposition` / `DatasetCartography` / `SelectivePrediction` /
`EfficiencyPareto` configuration section), the Phase10 statistical plots now use the canonical HMB
`PlotMetrics` record format (the histograms, boxplots, violins, and raincloud plots all render), and every
Phase10/Phase11 figure and table now resolves and uses the real dataset class names instead of the generic
`Class-0`/`Class-1` naming. The previous round renamed the model-zoo and fusion studies from the numbered
`Phase10`/`Phase11` scripts to the alternative `AltPhase1_ModelZooIndividualExperiments.py` and
`AltPhase2_TopKFusionStudy.py` scripts (an alternative approach outside the numbered analysis sequence) with every
setting moved from the command line into `config.pytorch.yaml`, and the numbered sequence now continues after
Phase9 with the new analysis phases `Phase10_ThresholdOptimizationAnalysis.py` and
`Phase11_MisclassificationStabilityAnalysis.py` (both reading the optional `ThresholdAnalysis` and `ErrorStability`
configuration sections).

## 10. Verify the Configuration and the Repository (Optional but Recommended)

```bash
# Validate the pipeline configuration before the first run: essential keys,
# types, untouched /path/to placeholders, and the smoke-test defaults.
python scripts/VerifyConfig.py

# Validate the governance surface locally (the same check CI runs).
python .github/scripts/CheckRepo.py

# Enforce the lint warning budget (the ratchet contract; budget 0).
python tools/RunLintBudget.py
```

## 11. Build the Documentation Locally (Optional)

```bash
# Install the pinned documentation toolchain.
pip install -r docs/requirements.txt

# Build the ReadTheDocs pages locally into _build/.
sphinx-build -M html docs _build

# Package a release archive locally with its SHA-256 checksum (the local twin
# of the release workflow; writes ReleaseArtifacts/ and SHA256SUMS.txt).
python tools/PackageRelease.py --version 2026-12-07
```
