# Advanced Vision Architecture Classification and Analysis Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python Version">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch Version">
  <img src="https://img.shields.io/badge/CUDA-GPU%20Accelerated-76B900?logo=nvidia&logoColor=white" alt="CUDA Accelerated">
  <img src="https://img.shields.io/badge/HMB%20Helpers-Integrated-2D963D?logo=python&logoColor=white" alt="HMB Helpers">
  <img src="https://img.shields.io/badge/License-Academic%20and%20Non--Commercial-orange" alt="License">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Architectures-EVA02%20%7C%20Swin%20%7C%20DeiT%20%7C%20ConvNeXt-8A2BE2" alt="Supported Architectures">
  <img src="https://img.shields.io/badge/XAI-GradCAM%20%7C%20RISE%20%7C%20Integrated%20Gradients-FFD700" alt="Explainable AI">
</p>

<p align="center">
  <a href="https://advanced-vision-architecture-classification-and-analysis-pipeline.readthedocs.io/">
    <img src="https://img.shields.io/badge/docs-ReadTheDocs-8ca1af?logo=readthedocs" alt="Documentation">
  </a>
  <a href="https://hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/">
    <img src="https://img.shields.io/badge/project_site-GitHub_Pages-0f6cbd?logo=github" alt="Project Site">
  </a>
  <a href="https://www.buymeacoffee.com/hossammbalaha">
    <img src="https://img.shields.io/badge/Buy_Me_A_Coffee-say_thanks-FFDD00?logo=buy-me-a-coffee&logoColor=black" alt="Buy Me A Coffee">
  </a>
</p>

<p align="center">
  <a href="https://hossambalaha.github.io/">
    <img src="https://img.shields.io/badge/Author-Hossam%20Magdy%20Balaha-1DA1F2?logo=github" alt="Author">
  </a>
</p>

## Table of Contents

- [Introduction](#introduction)
- [Author Information](#author-information)
- [Documentation](#documentation)
- [Conceptual Foundations](#conceptual-foundations)
- [Environment Setup](#environment-setup)
- [Dataset Organization](#dataset-organization)
- [Configuration Guide](#configuration-guide)
- [Execution Instructions](#execution-instructions)
- [Experimental Results](#experimental-results)
- [Advanced Features & Architectures](#advanced-features--architectures)
- [Advanced Model Evaluation & Analysis](#advanced-model-evaluation--analysis)
- [Threshold Optimization Analysis (
  `Phase10_ThresholdOptimizationAnalysis.py`)](#7-threshold-optimization-analysis-phase10_thresholdoptimizationanalysispy)
- [Misclassification Stability Analysis (
  `Phase11_MisclassificationStabilityAnalysis.py`)](#8-misclassification-stability-analysis-phase11_misclassificationstabilityanalysispy)
- [Ablation Effect Decomposition (
  `Phase12_AblationEffectDecomposition.py`)](#run-the-ablation-effect-decomposition-matched-pair-factor-effects)
- [Uncertainty Decomposition Analysis (
  `Phase13_UncertaintyDecompositionAnalysis.py`)](#run-the-uncertainty-decomposition-analysis-aleatoric-vs-epistemic)
- [Dataset Cartography & Label-Noise Audit (
  `Phase14_DatasetCartographyLabelNoise.py`)](#run-the-dataset-cartography--label-noise-audit-dataset-quality)
- [Selective Prediction & Risk-Coverage Analysis (
  `Phase15_SelectivePredictionRiskCoverage.py`)](#run-the-selective-prediction--risk-coverage-analysis-abstention-trade-off)
- [Accuracy-Efficiency Pareto Front Analysis (
  `Phase16_AccuracyEfficiencyParetoFront.py`)](#run-the-accuracy-efficiency-pareto-front-analysis-cross-model-trade-off)
- [Ordinal Agreement Analysis (
  `Phase17_OrdinalAgreementAnalysis.py`)](#9-ordinal-agreement-analysis-phase17_ordinalagreementanalysispy)
- [Model-Zoo Individual Experiments (
  `AltPhase1_ModelZooIndividualExperiments.py`)](#model-zoo-individual-experiments-altphase1_modelzooindividualexperimentspy)
- [Top-K Fusion Study (`AltPhase2_TopKFusionStudy.py`)](#top-k-fusion-study-altphase2_topkfusionstudy-py)
- [Execution Timing & Power Consumption Monitoring](#execution-timing--power-consumption-monitoring)
- [Output Structure & Interpretation](#output-structure--interpretation)
- [Example Console Output](#example-console-output)
- [Explainability & XAI Features](#explainability--xai-features)
- [Appendix: Inference Example](#appendix-inference-example)
- [Featured Projects](#featured-projects)
- [Support This Work](#support-this-work)
- [Known Issues & Updates](UPDATES.md)
- [Change Log](CHANGELOG.md)
- [Architecture](ARCHITECTURE.md)
- [Attribution](ATTRIBUTION.md)
- [Contributing](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security](SECURITY.md)
- [Disclaimer](DISCLAIMER.md)
- [Citation](CITATION.cff)
- [License](LICENSE)

---

## Introduction

This repository provides a robust, production-grade PyTorch pipeline for image classification utilizing advanced vision
architectures, including Vision Transformers (ViT), hybrid classical-quantum networks,
and other state-of-the-art architectures, including
Kolmogorov-Arnold Networks (KANs), Neural Ordinary Differential Equations (Neural ODEs), Spiking Neural Networks (SNNs),
Hypernetworks, Liquid State Space Vision Transformers (LiquidSSM-ViT), Test-Time Evolving Transformers (TTT-ViT), Tensor
Network Entangled Vision Transformers (TNE-ViT), and Diffusion-Prior Energy Vision Transformers (DiffEnergy-ViT).
It is specifically designed to accommodate students and researchers, offering an accessible yet
highly configurable framework. The pipeline supports automatic dataset splitting, advanced data preprocessing (including
histopathology-specific augmentations), multiple cutting-edge models, modern optimizers, comprehensive evaluation
metrics, result aggregation utilities, integrated Explainable AI (XAI) capabilities, and native Quantum Transfer
Learning via PennyLane. The pipeline also includes experimental support for Topological Wasserstein Loss to enforce
meaningful, linearly separable class clustering in the latent space. (Note: Full integration requires custom criterion
wrapping, as the standard HMB Training Pipeline currently falls back to standard classification loss for this feature.)

The numbered analysis sequence continues after the inference-efficiency profiling with seven further analysis
phases built on the exported artifacts of the existing experiments:
`Phase10_ThresholdOptimizationAnalysis.py` tunes one probability scale per class on the validation split through
a coordinate-ascent search (maximizing the configured `StatMetric`), applies the tuned thresholds to the target
split, and reports the paired bootstrap improvement with per-class metric deltas and cross-seed aggregation;
`Phase11_MisclassificationStabilityAnalysis.py` characterizes the failures - the per-class error rates, the top
confused class pairs, the confidence behavior of the correct versus the misclassified samples, and the per-sample
error stability across the seed runs (persistent errors versus fluctuating samples);
`Phase12_AblationEffectDecomposition.py` isolates the marginal effect of every experiment-grid factor through
matched-context pairings with bootstrapped confidence intervals and forest plots;
`Phase13_UncertaintyDecompositionAnalysis.py` splits the predictive uncertainty of every sample into its
aleatoric and epistemic components using the seed runs as a deep ensemble;
`Phase14_DatasetCartographyLabelNoise.py` maps every sample onto the dataset-cartography plane (the mean
confidence versus the cross-seed spread, partitioned into easy-to-learn, hard-to-learn, ambiguous, and borderline
regions) and exports the confident consistent label-noise candidates for manual review;
`Phase15_SelectivePredictionRiskCoverage.py` resolves the risk-coverage curves, the AURC and E-AURC, the minimal
coverage reaching every target accuracy, and the per-class retention when the model abstains; and
`Phase16_AccuracyEfficiencyParetoFront.py` continues from the Phase9 profiling by merging the cross-seed
accuracy distribution of every model with its efficiency profile into the Pareto fronts and the efficiency-ratio
rankings. All of these analysis phases resolve the real dataset class names from the dataset directory and use
them in every figure and table (never the generic `Class-0`/`Class-1` naming).

The repository additionally ships the model-zoo and fusion layer for architecture-selection studies as two
alternative-approach scripts (outside the numbered analysis sequence): `AltPhase1_ModelZooIndividualExperiments.py`
runs every configured architecture (the existing `ModelName` list of the configuration) as its own complete
individual experiment under the identical shared protocol (no baseline roles), exports the same interpretation
bundle as the main pipeline plus the probability-level extras, ranks the models by the probability-derived test
metrics, and resolves the top-K selection; `AltPhase2_TopKFusionStudy.py` fuses the top-K members' prediction
probabilities with six mechanisms (SoftVoting, HardVoting, GeometricMean, RankBorda, Stacking, and a learned
Squeeze-and-Excitation attention gate), each with the same interpretation bundle plus its own resource
profile, execution timing, power, energy, and CO2 profiling, aggregated significance tests, and fully
configuration-driven settings in `config.pytorch.yaml` (the command line carries only the optional `--config`
path; the zoo folder is resolved from `Fusion.ZooFolder` or discovered automatically). All of these scripts are
self-contained: the engines live as functions inside the phase files (no `src/` or `utils/` directory is
needed). See the [Change Log](CHANGELOG.md) for the latest changes.

## Author Information

- **Author:** Hossam Magdy Balaha
- **Online CV:** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

## Documentation

The repository ships a guided documentation set beside this README:

- **ReadTheDocs
  handbook:** [advanced-vision-architecture-classification-and-analysis-pipeline.readthedocs.io](https://advanced-vision-architecture-classification-and-analysis-pipeline.readthedocs.io/) —
  the [Getting Started](https://advanced-vision-architecture-classification-and-analysis-pipeline.readthedocs.io/en/latest/getting-started/)
  guide (environment, dataset layouts, first run, troubleshooting) and the
  [Phase Inventory](https://advanced-vision-architecture-classification-and-analysis-pipeline.readthedocs.io/en/latest/phases/)
  (every script's inputs, outputs, and configuration section). Built with Sphinx, MyST, and the
  Furo theme from this repository's `docs/` directory; `.readthedocs.yaml` wires the build and `docs/requirements.txt`
  pins the toolchain.
- **Project site on GitHub
  Pages:** [hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline](https://hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/) —
  the landing page with the pipeline overview, the phase guide, the author's featured projects, and the support page.
  Published automatically on every push to `main` that touches `docs/` (see `.github/workflows/gh-pages.yml`).
- **Local documentation build:**

  ```bash
  # Install the pinned documentation toolchain.
  pip install -r docs/requirements.txt

  # Build the ReadTheDocs pages locally into _build/.
  sphinx-build -M html docs _build
  ```

This README remains the exhaustive reference for the feature inventory, the configuration guide, and the
experimental results; the documentation pages complement it with the guided onboarding path. The step-by-step
execution sequence is in [Commands.md](Commands.md) and the design view is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Conceptual Foundations

Prior to examining the source code, it is advantageous to comprehend the underlying computational processes. The
following curated video resources, articles, and tutorials are recommended to establish a foundational understanding of
both the core mechanics and the advanced techniques utilized in this pipeline.

### General Deep Learning & PyTorch Fundamentals

1. [But what is a neural network? | Deep learning chapter 1 (3Blue1Brown)](https://www.youtube.com/watch?v=aircAruvnKk)
2. [A Gentle Introduction to Machine Learning](https://www.youtube.com/watch?v=Gv9_4yMHFhI)
3. [PyTorch Crash Course: Deep Learning in Python](https://www.youtube.com/watch?v=uq7sbUlIDR8)
4. [PyTorch in 1 Hour](https://www.youtube.com/watch?v=r1bquDz5GGA)

### Vision Transformers (ViT) & Modern Architectures

1. [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://www.youtube.com/watch?v=TrdevFK_am4)
2. [Vision Transformer Quick Guide - Theory and Code](https://www.youtube.com/watch?v=j3VNqtJUoz0)
3. [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://www.youtube.com/watch?v=tFYxJZBAbE8)
4. [Tokens-to-Token ViT: Training Vision Transformers from Scratch on ImageNet](https://www.youtube.com/watch?v=eaZt9asVYH0)

### Convolutional Neural Network (CNN) Foundations

1. [PyTorch CNN Part 1](https://www.youtube.com/watch?v=g6eHItPHd7k)
2. [PyTorch CNN Part 2](https://www.youtube.com/watch?v=_QpiHNykR9k)

### Explainable AI (XAI) & Interpretability *(Crucial for the XAI Scripts)*

1. [ACM AI Reading Group 2/20 Session: Sanity Checks for Saliency Maps](https://www.youtube.com/watch?v=naxbilQxxPM)
2. [Grad-CAM](https://www.youtube.com/watch?v=COjUB9Izk6E)
3. [Integrated Gradients Explained — Theory, Axioms & Python Implementation](https://www.youtube.com/watch?v=CpiX4WurL7w)
4. [RISE (randomized input sampling for explanation of black box models)](https://www.youtube.com/watch?v=VjchURwP1j8)

### Model Calibration & Uncertainty Quantification *(Crucial for the Calibration Analysis)*

1. [PR-075: On Calibration of Modern Neural Networks (2017)](https://www.youtube.com/watch?v=odNHEkfJAc4)
2. [Model Calibration - Estimated Calibration Error (ECE) Explained](https://www.youtube.com/watch?v=NDY2fH1FitQ)

### Robustness, Perturbations, and Domain Shift *(Crucial for the Robustness Analysis)*

1. [PR-277: Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://www.youtube.com/watch?v=EE4BxrAbNM8)
2. [ImageNet-D: Benchmarking Neural Network Robustness on Diffusion Synthetic Object @CVPR2024 Highlight](https://www.youtube.com/watch?v=CQm2oDfCvR8)

### Representation Learning & Latent Space Analysis *(Crucial for the Embedding Analysis)*

1. [How to Use t-SNE Effectively: Distill's Classic, Read and Highlighted](https://www.youtube.com/watch?v=4cDoRtr5aLo)
2. [UMAP Dimension Reduction, Main Ideas!!!](https://www.youtube.com/watch?v=eN0wFzBA4Sc)
3. [Cluster Analysis in Python - Silhouette, Calinski Harabasz, and Davies Bouldin for KMeans](https://www.youtube.com/watch?v=MHnoWsBJpeM)

### Statistical Significance in Machine Learning *(Crucial for the Cross-Experiment Statistics)*

1. [Statistical Significance and p-Values Explained Intuitively](https://www.youtube.com/watch?v=DAkJhY2zQ3c)
2. [What is a Raincloud Plot? [Simply explained]](https://www.youtube.com/watch?v=ituWaiJu3nI)

### Digital Pathology & Histopathology Preprocessing *(Crucial for Medical Imaging)*

1. [122 - Normalizing H&E images and digitally separating Hematoxylin and Eosin components](https://www.youtube.com/watch?v=yUrwEYgZUsA)
2. [304 - Augmentation of histology images to train stain-agnostic deep learning models](https://www.youtube.com/watch?v=SuDtHqtC5OE)

### Topological Data Analysis & Advanced Loss Functions *(Crucial for `WassersteinTopologicalLoss`)*

1. [Persistent Homology | Introduction & Python Example Code](https://www.youtube.com/watch?v=5ezFcy9CIWE)
2. [Wasserstein Distance & Optimal Transport — Fully Explained](https://www.youtube.com/watch?v=88ONbF_b3VE)
3. [Contrastive Learning - 5 Minutes with Cyrill](https://www.youtube.com/watch?v=sftIkJ8MYL4)

## Environment Setup

### 1. Install Python

Navigate to [Python.org](https://www.python.org/downloads/) and download Python 3.9 or newer.  
**Critical for Windows Users:** Ensure the checkbox labeled "Add Python to PATH" is selected during installation.  
**Alternative:** Download [Anaconda](https://www.anaconda.com/download) for a pre-configured scientific environment.

### 2. Install Required Libraries

Open your Command Prompt (Windows) or Terminal (Mac/Linux) and execute the following commands:

```bash
# Install the core required libraries.
pip install numpy seaborn matplotlib scikit-learn pillow pyyaml split-folders tqdm torch torchvision torchaudio timm ftfy regex

# Install OpenAI CLIP directly from the official repository.
pip install git+https://github.com/openai/CLIP.git

# Install state-of-the-art optimizers for advanced Vision Transformer training.
pip install lion-pytorch prodigyopt schedulefree

# Install PennyLane for quantum machine learning and hybrid classical-quantum models.
pip install pennylane

# Install the HMB Helpers Package for Explainable AI (XAI), efficiency profiling, and advanced utility functions.
pip install "hmb-helpers[cv,pytorch]"

# Install the optional resource-monitoring sensors used by the model-zoo and
# fusion studies (CPU utilization/RAM via psutil, and GPU power draw via NVML).
pip install psutil nvidia-ml-py
```

*(Note: For GPU acceleration, visit the [PyTorch installation page](https://pytorch.org/get-started/locally/) to obtain
the correct CUDA command. A CUDA-enabled GPU is strongly recommended for Vision Transformers.)*

## Dataset Organization

The pipeline automatically manages dataset partitioning. Manual creation of training, validation, and testing
directories is unnecessary.

Create a root directory (e.g., `Dataset`) and place your images into class-specific subdirectories:

```text
Dataset/
├── ClassA/          <-- Folder name becomes the class name.
│   ├── img1.jpg
│   └── img2.png
├── ClassB/          <-- Another class.
│   ├── img3.jpg
│   └── img4.png
└── ClassC/          <-- Multiple classes are supported.
    └── img5.jpg
```

Upon execution, the code detects the absence of `train`, `val`, and `test` directories and automatically partitions the
data using the `split-folders` library with the ratio and seed configured under the optional `DataSplit` section of
`config.pytorch.yaml` (80% training, 10% validation, 10% testing with seed 1337 by default). If the splits already
exist, they are utilized directly.

## Configuration Guide

The pipeline utilizes a YAML configuration file to manage parameters, facilitating reproducible experiments and grid
searches. Create a file named `config.pytorch.yaml` in your working directory.

### Example Configuration File

```yaml
# =======================================================================================
# ADVANCED VISION ARCHITECTURE CLASSIFICATION AND ANALYSIS PIPELINE - CONFIGURATION FILE
# =======================================================================================

# --- Data and Output Paths ---
DataDir: "/path/to/your/dataset"
OutputDir: "/path/to/your/output"

# --- Experiment Grid ---
ModelName:
  - "SwinTransformerV2"
  - "EVA02"
  - "QuantumResNet"

Optimizer:
  - "Prodigy"

LossFunction:
  - "Focal"

# --- Training Hyperparameters ---
ImageSize: 224
BatchSize: 64
LearningRate: 0.0001
NumEpochs: 500
UseAugmentation: true
Device: "cuda"
Patience: 25

# --- Pipeline Control Parameters ---
# Criterion to judge the best model for checkpointing and early stopping ("val_loss", "val_accuracy", "both").
JudgeBy: "val_accuracy"

# Save a checkpoint every N epochs. Set to null to disable periodic saving.
SaveEvery: null

# Maximum gradient norm for clipping. Set to null to disable gradient clipping.
MaxGradNorm: null

# Whether to resume training from the last checkpoint if it exists.
ResumeFromCheckpoint: false

# --- Advanced Training Techniques ---
UseAmp: true
AccumulationSteps: 1
UseEma: true
UseMixup: false
MixupAlpha: 0.2
CutmixAlpha: 1.0
LabelSmoothing: 0.1
Scheduler: "None"

# --- Histopathology Specific Options ---
UseStainJitter: false
UseBackgroundRemoval: false
UseColorDeconvolution: false

# --- Topological Wasserstein Loss Hyperparameters ---
UseTopoWassersteinLoss: true
Epsilon: 0.1
LambdaTopo: 0.1
LambdaContrastive: 0.1

# --- Multi-Trial Execution ---
Seeds: [ 42, 43, 44, 45, 46 ]
```

### Key Configuration Parameters Explained

- `ModelName`, `Optimizer`, `LossFunction`: Accepting lists allows the script to automatically iterate through all
  combinations, creating separate output directories for each experiment.
- `UseAmp`: Enables Automatic Mixed Precision, halving memory usage and accelerating training.
- `UseEma`: Enables Exponential Moving Average of model weights, improving generalization.
- `UseMixup`: Blends images and labels to prevent overfitting.
- `UseColorDeconvolution`: Separates Hematoxylin and Eosin stains, highly beneficial for medical imaging.
- `UseBackgroundRemoval`: Masks out white background using Otsu's thresholding.
- `UseTopoWassersteinLoss`: Enables the novel Topological Wasserstein Loss for improved feature space distributional
  alignment and spatial constraints.
- `Epsilon`, `LambdaTopo`, `LambdaContrastive`: Hyperparameters controlling the entropic regularization and weighting
  factors for the topological spatial penalty and contrastive loss.
- `Seeds`: A list of random seeds to ensure statistical significance through multi-trial execution.
- `DataSplit`: The optional knobs of the automatic train/validation/test split - the split ratio (`Ratio`, defaulting
  to `[0.8, 0.1, 0.1]`) and the split seed (`Seed`, defaulting to `1337`). The section is ignored whenever the
  dataset already provides `train`/`val`/`test` folders, and the whole section can be omitted to keep the defaults.
- `UsePretrainedCustomModels`: Enables partial ImageNet weight transfer for custom from-scratch architectures (e.g.,
  KAN, Neural ODE, Spiking).
- `PretrainedModelName`: Specifies the `timm` model name (e.g., `vit_base_patch16_224`) to use as the source for
  pretrained weights when `UsePretrainedCustomModels` is enabled.
- `JudgeBy`: Criterion used to determine the "best" model for checkpointing and early stopping (e.g., `"val_loss"`,
  `"val_accuracy"`, or `"both"`).
- `SaveEvery`: Saves a model checkpoint every N epochs. Set to `null` to disable periodic saving and rely only on the
  best-model checkpoint.
- `MaxGradNorm`: Maximum gradient norm for gradient clipping to prevent exploding gradients. Set to `null` to disable.
- `ResumeFromCheckpoint`: If `true`, automatically resumes training from the latest saved checkpoint in the output
  directory.
- `Robustness`: The optional knobs of the robustness analysis of `Phase5_RobustnessPerturbationAnalysis.py` - the
  perturbation families (`Perturbations`), the severity levels (`SeverityLevels`), the maximum evaluated sample count
  (`MaxSamples`), the evaluated split (`Subset`), and the figure resolution (`Dpi`). Every key defaults to the exact
  previous behavior, so the whole section can be omitted.
- `ThresholdAnalysis`: The optional knobs of `Phase10_ThresholdOptimizationAnalysis.py` - the tuning split
  (`TuningSplit`), the candidate scale grid (`ScaleGrid`), the coordinate-ascent sweep count (`CoordinateAscentPasses`),
  the bootstrap count and seed of the improvement distribution, and the figure resolution (`Dpi`). Every key defaults to
  a sensible value, so the whole section can be omitted.
- `ErrorStability`: The optional knobs of `Phase11_MisclassificationStabilityAnalysis.py` - the overconfidence
  threshold (`ConfidenceThreshold`), the number of reported top confused class pairs (`TopConfusedPairs`), and the
  figure resolution (`Dpi`). Every key defaults to a sensible value, so the whole section can be omitted.
- `AblationEffect`: The optional knobs of `Phase12_AblationEffectDecomposition.py` - the studied experiment-grid
  factors (`Factors`), the minimum number of shared seed runs a comparison needs for a confidence interval
  (`MinSeedsForCI` - comparisons with fewer shared seeds keep their mean delta but are reported without a CI and are
  never flagged significant), the bootstrap count and seed of the mean paired deltas, and the figure resolution (`Dpi`).
  Every key defaults to a sensible value, so the whole section can be omitted.
- `UncertaintyDecomposition`: The optional knobs of `Phase13_UncertaintyDecompositionAnalysis.py` - the number of
  exported most-uncertain samples (`TopUncertainSamples`) and the figure resolution (`Dpi`). Every key defaults to
  a sensible value, so the whole section can be omitted.
- `DatasetCartography`: The optional knobs of `Phase14_DatasetCartographyLabelNoise.py` - the learnability-region
  boundaries (`HighConfidence`, `LowConfidence`, `StdThreshold`), the label-noise candidate rules (`MinAgreement`,
  `TopCandidates`), the correctness-profile bins (`ConfidenceBins`), and the figure resolution (`Dpi`). Every key
  defaults to a sensible value, so the whole section can be omitted.
- `SelectivePrediction`: The optional knobs of `Phase15_SelectivePredictionRiskCoverage.py` - the target
  accuracies whose minimal coverage is resolved (`TargetAccuracies`) and the figure resolution (`Dpi`). Every
  key defaults to a sensible value, so the whole section can be omitted.
- `EfficiencyPareto`: The optional knobs of `Phase16_AccuracyEfficiencyParetoFront.py` - the efficiency dimensions
  of the Pareto fronts (`Dimensions`), the warmup and timed forward-pass counts of the local latency re-measurement
  that backs up the HMB micro-benchmark whenever it returns an invalid latency (`LatencyWarmupIterations`,
  `LatencyMeasureIterations`), the GFLOPs recount switch of the attention-aware PyTorch flop counter (`RecountGFLOPs`),
  and the figure resolution (`Dpi`). Every key defaults to a sensible value, so the whole
  section can be omitted.
- `ModelZoo`, `Fusion`, `Project`, `ResourceMonitoring`, `StatisticalValidation`, and `Visualization`: the
  alternative-approach study sections consumed by `AltPhase1_ModelZooIndividualExperiments.py` and
  `AltPhase2_TopKFusionStudy.py` (which run every setting from these sections; the command line carries only the
  optional `--config` path). `Fusion.ZooFolder` points at a finished model-zoo study folder or stays `null` to
  discover the newest `ViT-ModelZoo_<Timestamp>` folder automatically.

## Execution Instructions

### 1. Run the Main Pipeline

Open your terminal, navigate to the script directory, and execute:

```bash
# Execute the main pipeline script.
python Phase1_PyTorchPretrainedViTPipeline.py
```

*(Ensure your configuration file is named `config.pytorch.yaml` or specify it via `--config YourConfig.yaml`)*

### 2. Monitor Training

The script will print real-time training and validation metrics, automatically save the best model, and generate
visualizations upon completion.

### 3. Result Aggregation (For Multi-Seed Experiments)

After running multiple seeds, aggregate the results to compute statistical summaries required for rigorous reporting:

```bash
# 1. Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py

# 2. Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

### 4. Execute Advanced Model Analysis (Optional but Recommended)

After the main pipeline completes, you can run the dedicated analysis scripts to generate supplementary materials
useful for advanced research and detailed reporting:

```bash
# 1. Inference Efficiency Profiling
python Phase9_InferenceEfficiencyProfiling.py

# 2. Model Calibration Analysis
python Phase4_ModelCalibrationAnalysis.py

# 3. Robustness & Perturbation Analysis
python Phase5_RobustnessPerturbationAnalysis.py

# 4. Cross-Experiment Statistical Analysis (Requires multiple seed folders)
python Phase8_CrossExperimentStatisticalAnalysis.py

# 5. Representation Learning & Latent Space Analysis
python Phase6_RepresentationLearningEmbeddings.py

# 6. Minority Class Precision-Recall Curves
python Phase7_MinorityClassPrecisionRecallCurves.py

# 7. Threshold Optimization Analysis (per-class decision thresholds).
python Phase10_ThresholdOptimizationAnalysis.py

# 8. Misclassification Stability Analysis (failure and cross-seed stability).
python Phase11_MisclassificationStabilityAnalysis.py

# 9. Ablation Effect Decomposition (matched-pair factor effects with bootstrap CIs).
python Phase12_AblationEffectDecomposition.py

# 10. Uncertainty Decomposition (aleatoric vs epistemic across the seed ensemble).
python Phase13_UncertaintyDecompositionAnalysis.py

# 11. Dataset Cartography and Label-Noise Audit (learnability regions + candidates).
python Phase14_DatasetCartographyLabelNoise.py

# 12. Selective Prediction and Risk-Coverage (AURC, E-AURC, coverage targets).
python Phase15_SelectivePredictionRiskCoverage.py

# 13. Accuracy-Efficiency Pareto Front (cross-model trade-off analysis).
python Phase16_AccuracyEfficiencyParetoFront.py

# A1. Model-Zoo Individual Experiments (top-K selection for the fusion study).
python AltPhase1_ModelZooIndividualExperiments.py

# A2. Top-K Fusion Study (six probability-level fusion mechanisms).
python AltPhase2_TopKFusionStudy.py
```

### Run the Threshold Optimization Analysis (Per-Class Decision Thresholds)

`Phase10_ThresholdOptimizationAnalysis.py` is a post-hoc decision-threshold analysis of the exported detailed
prediction tables of the reference experiment (resolved through `RawResults.csv` and the `StatMetric` key exactly
like the other analysis phases). One probability scale per class is tuned on the tuning split
(`ThresholdAnalysis.TuningSplit`,
the validation split by default) through a coordinate-ascent search over the candidate grid
(`ThresholdAnalysis.ScaleGrid`), maximizing the configured metric, and the tuned scales are then applied to the
target split (`TargetSplit`) and compared against the plain argmax baseline. Every seed run reports the
baseline-versus-tuned objective on both splits, the paired bootstrap distribution of the test improvement with
its confidence interval, and the per-class precision/recall/F1 deltas; the phase closes with the aggregated
cross-seed summary, the per-class scale profiles, and the statistical plots of the improvement distributions.
Values below 1.0 suppress a class and values above 1.0 boost it - typically lifting the recall of minority classes
at a small precision cost, exactly the operating-point question left open by the Phase7 precision-recall curves.

```bash
python Phase10_ThresholdOptimizationAnalysis.py
```

### Run the Misclassification Stability Analysis (Failure Structure Across Seeds)

`Phase11_MisclassificationStabilityAnalysis.py` answers where the model errs (per-class error rates with the
cross-seed mean and standard deviation, the mean confusion matrix, and the top confused class pairs), how confident
it is when it errs (the confidence distributions of the correct versus the misclassified samples, the
overconfident-error rate above `ErrorStability.ConfidenceThreshold`, and the confidence separation AUC), and how
stable the failures are across the seed runs (the per-sample error counts over the aligned test sets, the persistent
errors, the fluctuating samples, and the stable-correct majority, plus the error-stability curve). The stability
section is computed whenever the seed runs share the identical aligned test set (the folder-based dataset layout);
otherwise the per-seed analyses remain valid and the stability section is skipped with a message.

```bash
python Phase11_MisclassificationStabilityAnalysis.py
```

### Run the Ablation Effect Decomposition (Matched-Pair Factor Effects)

`Phase12_AblationEffectDecomposition.py` isolates the marginal effect of every experiment-grid factor exactly as a
top-tier ablation study requires. The records of `RawResults.csv` are grouped into matched contexts in which every
factor except the studied one is identical (`AblationEffect.Factors` defaults to the `ModelName`, `OptimizerName`,
`BatchSize`, and `LossFunction` columns Phase2B builds from the experiment names), the seed runs of two factor values
inside the same context are paired by their run names, and the per-seed deltas of the configured `StatMetric` are
bootstrapped into the confidence interval of the mean marginal effect. Comparisons sharing at least
`AblationEffect.MinSeedsForCI` seed runs are flagged significant when their interval excludes zero; comparisons
sharing fewer seed runs (for example a grid cell executed with a single seed) keep their mean delta but are reported
without a confidence interval and are never flagged significant - the `AblationComparisons.csv` table discloses the
estimability in its `CIEstimable` column. One forest plot per factor renders the effect sizes (the non-estimable
comparisons in gray), and the pooled means of every factor value close the phase. This is the table a reviewer asks
for first.

```bash
python Phase12_AblationEffectDecomposition.py
```

### Run the Uncertainty Decomposition Analysis (Aleatoric vs Epistemic)

`Phase13_UncertaintyDecompositionAnalysis.py` treats the seed runs of the reference experiment as a deep ensemble
over the identical aligned test set and splits the total predictive uncertainty of every sample into its aleatoric
component (the mean entropy of the seed distributions - the irreducible data noise) and its epistemic component (the
mutual information between the members and the label - the reducible model uncertainty). The phase exports the
per-sample decomposition, the per-class profiles with the real class names, the separation AUC of the epistemic
component against the ensemble errors, the most epistemically uncertain samples, and the uncertainty landscape
figures (the aleatoric-versus-epistemic scatter, the per-class bars, and the pooled histograms).

```bash
python Phase13_UncertaintyDecompositionAnalysis.py
```

### Run the Dataset Cartography & Label-Noise Audit (Dataset Quality)

`Phase14_DatasetCartographyLabelNoise.py` maps every sample of the reference experiment onto the dataset
cartography plane: the X axis is the mean confidence across the seed runs, the Y axis is the confidence spread, and
the plane is partitioned into the learnability regions by the configured boundaries
(`DatasetCartography.HighConfidence`, `LowConfidence`, and `StdThreshold`): easy-to-learn, hard-to-learn,
ambiguous, and borderline. The label-noise audit additionally exports the samples the ensemble consistently
(`MinAgreement`) and confidently (`HighConfidence`) predicts as another class than the annotated label - the
`LabelNoiseCandidates.csv` table of suspected label errors for manual review. The phase closes with the
cartography plane, the per-class region distribution, and the correctness-versus-confidence profile.

```bash
python Phase14_DatasetCartographyLabelNoise.py
```

### Run the Selective Prediction & Risk-Coverage Analysis (Abstention Trade-off)

`Phase15_SelectivePredictionRiskCoverage.py` ranks every sample of every seed run by the model confidence and
sweeps the coverage of the most-confident predictions: the risk-coverage curves with the cross-seed mean, the AURC
and E-AURC of every seed run (the excess area against the optimal ordering), the minimal coverage reaching every
configured target accuracy (`SelectivePrediction.TargetAccuracies`), and the per-class retention at the strictest
target - which classes stay covered and which are abandoned when the model abstains. The phase answers the
safety-critical question every medical-imaging reviewer asks: how much accuracy improves with abstention.

```bash
python Phase15_SelectivePredictionRiskCoverage.py
```

### Run the Accuracy-Efficiency Pareto Front Analysis (Cross-Model Trade-off)

`Phase16_AccuracyEfficiencyParetoFront.py` continues from the Phase9 inference-efficiency profiling: every model of
the grid is resolved from `RawResults.csv` and profiled with the same HMB efficiency protocol, every returned
latency is validated (an invalid zero or non-finite HMB micro-benchmark result - observed on `SwinTransformerV2` -
is re-measured locally with a synchronized warmup-plus-timed forward harness and stamped with its source in the
`LatencySource` column), and the inference cost is recounted with the attention-aware PyTorch flop counter
(`EfficiencyPareto.RecountGFLOPs`, multiply-accumulate convention - restoring the literature-comparable GFLOPs of
the transformer architectures the layer-level profiler undercounts; the raw HMB value stays in `HmbTotalGFLOPs`).
The validated measurements are merged with the cross-seed accuracy distribution of every model (the mean and
standard deviation of the `StatMetric` across the seed runs). The merged table powers the Pareto fronts of the
accuracy against every configured efficiency dimension (`EfficiencyPareto.Dimensions`: the latency, GFLOPs,
parameters, and peak memory by default), the efficiency-ratio rankings (the accuracy per ms, per GFLOP, per million
parameters, and per memory MB), and the trade-off figures with the Pareto members highlighted and the cross-seed
accuracy error bars.

```bash
python Phase16_AccuracyEfficiencyParetoFront.py
```

### Run the Model-Zoo Individual Experiments (Alternative Top-K Selection)

`AltPhase1_ModelZooIndividualExperiments.py` (an alternative approach standing outside the numbered analysis
sequence) runs every architecture of the existing `ModelName` list (or the optional `ModelZoo.Models` override) as
its **own complete individual experiment** through the same main pipeline (`Phase1_PyTorchPretrainedViTPipeline.py`)
and the identical shared training protocol (same data split, same optimizer, same loss function, same seed, same
hyperparameters - all inherited from the existing configuration keys). No model plays the baseline of another
model; the zoo treats every architecture as an equal independent candidate. Each model then owns its full
artifact bundle: checkpoint, training curves, the complete per-split interpretation set of the main pipeline plus
the probability-level extras, its own `ExecutionLog.log`, and its own resource profile. Finally, the zoo layer
ranks the models by the configured probability-derived metric (`ModelZoo.SelectionMetric`: `TestMacroF1`,
`TestAccuracy`, or `TestRocAuc`), resolves the top-K members (`ModelZoo.TopK`), and runs the pairwise McNemar
significance tests between all models. Every setting comes from `config.pytorch.yaml` (the command line carries
only the optional `--config` path).

```bash
# Full zoo study over the existing ModelName list with the shared seed.
python AltPhase1_ModelZooIndividualExperiments.py

# Optional shared-protocol overrides live in the ModelZoo section of config.pytorch.yaml
# (Models, Seed, SelectionMetric, TopK, OptimizerName, LossFunction, NumEpochs, BatchSize,
#  ImageSize, LearningRate, Patience, Scheduler, Device);
# every null/empty key inherits the existing top-level configuration above.
```

### Run the Top-K Fusion Study (Prediction-Probability Fusion)

`AltPhase2_TopKFusionStudy.py` (an alternative approach standing outside the numbered analysis sequence) fuses the
top-K members' prediction probabilities at the **probability level** with six mechanisms, each fit on the members'
validation probabilities and evaluated on the held-out test probabilities. The zoo folder comes from the
`Fusion.ZooFolder` key of `config.pytorch.yaml`, or - when left null - is discovered automatically as the newest
`ViT-ModelZoo_<Timestamp>` study folder under the results root, so the study runs without any command-line
argument beyond the optional `--config` path.

| Mechanism       | Description                                                                                                                                                   |
|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `SoftVoting`    | Weighted arithmetic mean; simplex weights grid-searched on validation Macro-F1 (`Fusion.WeightGridStep`).                                                     |
| `HardVoting`    | Majority vote over member predictions with summed-probability tie-breaks.                                                                                     |
| `GeometricMean` | Mean of log-probabilities (consensus sharpening, calibration-robust).                                                                                         |
| `RankBorda`     | Borda count over per-member class rankings (ordinal only).                                                                                                    |
| `Stacking`      | Multinomial logistic-regression meta-learner over concatenated probabilities.                                                                                 |
| `SEAttention`   | Learned **Squeeze-and-Excitation attention** gate: a bottleneck MLP with sigmoid outputs re-scales every member-class probability channel before aggregation. |

Every mechanism gets its own bundle under the fusion study folder (fit curve, learned parameters, weight and gate
figures, `FusionState.p`, resource profile, per-split evaluation artifact sets, and per-sample predictions with both
the member and the fused probability columns), plus the aggregated comparison, the ranking, the member agreement
matrix, and the McNemar significance tests against the best individual member. The report explicitly records whether
the best mechanism beats the best individual member (`BestMechanismBeatsBestMember` in `FusionReport.json`) for the
contribution claim.

```bash
# Fuse the zoo's automatic top-K selection; the zoo folder is resolved from
# Fusion.ZooFolder (null = the newest ViT-ModelZoo_<Timestamp> study folder).
python AltPhase2_TopKFusionStudy.py

# Member and mechanism overrides live in the Fusion section of config.pytorch.yaml
# (ZooFolder, Members, Mechanisms, and the per-mechanism hyperparameters).
```

## Experimental Results

To demonstrate the robustness and generalization capabilities of the pipeline, the model was evaluated on
the [Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification/data)
available on Kaggle. This dataset comprises 6 distinct classes: cardboard, glass, metal, paper, plastic, and trash.

### Evaluation Metrics

The model was tested on a held-out test set of 257 images. The pipeline achieved an overall **Accuracy of 93.39%** and a
**Macro F1-Score of 0.92**, indicating strong performance across all categories.

#### Classification Report

```text
              precision    recall  f1-score   support

   cardboard       1.00      0.88      0.94        41
       glass       0.94      0.98      0.96        51
       metal       0.95      1.00      0.98        41
       paper       0.92      0.95      0.93        60
     plastic       0.98      0.86      0.91        49
       trash       0.70      0.93      0.80        15

    accuracy                           0.93       257
   macro avg       0.92      0.93      0.92       257
weighted avg       0.94      0.93      0.93       257
```

#### Confusion Matrix

The following table illustrates the classification distribution across the 6 categories:

| Actual \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|--------------------|-----------|-------|-------|-------|---------|-------|
| **cardboard**      | 36        | 0     | 0     | 5     | 0       | 0     |
| **glass**          | 0         | 50    | 1     | 0     | 0       | 0     |
| **metal**          | 0         | 0     | 41    | 0     | 0       | 0     |
| **paper**          | 0         | 0     | 0     | 57    | 1       | 2     |
| **plastic**        | 0         | 2     | 1     | 0     | 42      | 4     |
| **trash**          | 0         | 1     | 0     | 0     | 0       | 14    |

### Analytical Observations

- **Metal** and **Glass** exhibited near-perfect recall and precision, demonstrating robust feature extraction for
  rigid, reflective materials.
- **Cardboard** and **Plastic** showed high precision but slightly lower recall, suggesting that a minority of instances
  were misclassified as paper or trash due to visual similarities.
- **Trash** achieved the lowest precision (0.70), which is expected given its high visual variance and inherent overlap
  with other categories, though it maintained a high recall (0.93).

## Advanced Features & Architectures

### Supported Model Architectures

- `StandardViT`: The foundational Vision Transformer.
- `T2TViT`: Tokens-to-Token ViT for progressive tokenization.
- `HierarchicalViT`: Custom hierarchical transformer with patch merging.
- `CLIPViT`: Utilizes OpenAI's frozen CLIP visual encoder for zero-shot feature extraction.
- `SwinTransformer` / `SwinTransformerV2`: Hierarchical models using shifted windows.
- `DeiT`: Data-efficient Image Transformer for smaller datasets.
- `ConvNeXt` / `ConvNeXtV2`: Modernized hybrid CNN-Transformer architectures.
- `MaxViT`: Multi-axis Vision Transformer combining global and local attention.
- `BEiT`: Bidirectional Encoder representation from Image Transformers.
- `FastViT`: Ultra-fast mobile ViT combining CNN spatial mixing with global attention.
- `EVA02`: State-of-the-art model utilizing masked image modeling and CLIP distillation.
- `EVA02Large`: High-resolution (448x448) variant of EVA-02 for fine-grained feature extraction.
- `ConvNeXtLargeCLIP`: ConvNeXt Large model with robust CLIP (LAION-2B) pre-training.
- `SwinTransformerLarge384`: Swin Large model optimized for 384x384 high-resolution input.
- `EfficientNetV2Large`: Highly efficient, robust feature extraction model.
- `QuantumResNet`: A hybrid classical-quantum architecture utilizing a pre-trained ResNet152 feature extractor, coupled
  with a custom dimensionality reduction block and a PennyLane variational quantum circuit for advanced latent space
  classification.
- `VisionKANModel`: Kolmogorov-Arnold Network-based Vision Transformer replacing standard MLPs with learnable KAN layers
  for superior interpretability and parameter efficiency.
- `NeuralODEViTModel`: Continuous-depth Vision Transformer modeling hidden state dynamics via Neural Ordinary
  Differential Equations for adaptive computation and memory efficiency.
- `SpikingViTModel`: Spiking Vision Transformer incorporating biologically plausible Leaky Integrate-and-Fire neurons
  for ultra-low power consumption and event-driven processing.
- `HypernetworkViTModel`: Hypernetwork-based Vision Transformer utilizing a secondary network to dynamically generate
  primary model weights for extreme compression and rapid adaptation.
- `LiquidSSMViTModel`: Liquid State Space Vision Transformer merging Liquid Time-Constant ODEs with linear-time State
  Space Models for continuous-time, adaptive receptive fields.
- `TestTimeEvolvingViTModel`: Test-Time Evolving Transformer incorporating a self-supervised auxiliary head for
  continuous feature adaptation during inference.
- `TensorNetworkEntangledViTModel`: Tensor Network Entangled Vision Transformer replacing standard attention with Matrix
  Product States for exponential parameter compression.
- `DiffusionPriorEnergyViTModel`: Diffusion-Prior Energy Vision Transformer utilizing Energy-Based Models for
  unparalleled out-of-distribution detection.
- `FractalResonanceViTModel`: Fractal-Resonance Vision Transformer utilizing harmonic resonance and fractal
  dimensionality for multi-scale feature extraction without standard convolutions.
- `TopologicalQuantumViTModel`: Topological Quantum Vision Transformer computing attention weights based on persistent
  homology and Betti numbers for extreme robustness to spatial deformations.
- `HolographicInterferenceViTModel`: Holographic Interference Vision Transformer encoding spatial features as phase and
  amplitude holograms for ultra-dense parallel processing.
- `NeuromorphicLiquidStateViTModel`: Neuromorphic Liquid State Machine combining reservoir computing with spiking
  dynamics for extreme one-shot adaptation and temporal-spatial continuity.

**Pretrained Weight Transfer for Custom Models:** All custom from-scratch architectures (VisionKAN, NeuralODE, Spiking,
Hypernetwork, LiquidSSM, TestTimeEvolving,
TensorNetworkEntangled, DiffusionPriorEnergy, FractalResonance, TopologicalQuantum,
HolographicInterference, NeuromorphicLiquidState) support partial ImageNet pretrained
weight transfer. When enabled, the patch embedding, class token, positional encoding,
layer normalization, and classification head are initialized from a pretrained ViT-Base
model, while the custom architectural blocks remain randomly initialized. This provides
a significant performance boost on small-to-medium datasets by utilizing rich visual
priors learned from 1.2 million ImageNet images.

### Advanced Optimizers

- **Standard:** Adam, AdamW, SGD, RMSprop, RAdam.
- **Next-Generation:**
    - `Lion`: EvoLved Sign Momentum (saves memory, faster convergence).
    - `Prodigy`: Auto-tunes learning rate dynamically.
    - `ScheduleFreeAdamW`: Schedule-free optimization.
    - `Sophia`: Second-order optimizer using curvature information (implemented natively to avoid package conflicts).

### Comprehensive Evaluation Metrics

The pipeline automatically calculates and exports:

- Confusion Matrices (Visual and CSV)
- ROC Curves and AUC-ROC
- Classification Reports (Precision, Recall, F1-Score)
- Macro, Micro, and Weighted averages for: Precision, Recall, F1, Accuracy, Specificity, Balanced Accuracy (BAC),
  Matthews Correlation Coefficient (MCC), Youden's Index, and Yule's Q.

## Advanced Model Evaluation & Analysis

The pipeline includes dedicated scripts for comprehensive model evaluation beyond standard accuracy. These steps ensure
statistical rigor, robustness, and deep interpretability for research and production environments.

### 1. Inference Efficiency Profiling (`Phase9_InferenceEfficiencyProfiling.py`)

- **Purpose:** Quantifies the computational cost of models to establish Pareto-optimal trade-offs between accuracy and
  efficiency, a mandatory metric for deployment feasibility.
- **Output:** Multi-metric Pareto fronts, parameter counts, latency comparisons, stacked memory breakdowns, GFLOPs,
  throughput, and efficiency summary dashboards.
- **Usage:** Profiles specified models using a dummy input by utilizing the modular `ProfileModelEfficiency` function
  from `HMB.Examples.ModelsInferenceEfficiencyProfiling`. It then utilizes `HMB.PyTorchModelMemoryProfiler` and
  `HMB.PlotsHelper.EfficiencyPlotter` to generate high-quality efficiency visualizations and detailed CamelCase
  JSON profiles (e.g., `ModelNameDetailedProfile.json`).

### 2. Model Calibration Analysis (`Phase4_ModelCalibrationAnalysis.py`)

- **Purpose:** Evaluates whether the model's confidence aligns with its actual accuracy, a critical requirement for safe
  clinical deployment.
- **Output:** Expected Calibration Error (ECE) metric (printed to the console) and a high-quality Reliability
  Diagram (`ReliabilityDiagram.pdf`).
- **Usage:** Automatically evaluates the test set using `HMB.PerformanceMetrics.ComputeECEPlotReliability` to detect
  overconfidence or underconfidence in predictions by binning probabilities and visualizing the calibration curve.

### 3. Robustness & Perturbation Analysis (`Phase5_RobustnessPerturbationAnalysis.py`)

- **Purpose:** Quantifies model resilience against real-world imaging degradations to ensure safe and reliable clinical
  deployment.
- **Output:** Mean Corruption Error (mCE) metrics, high-resolution accuracy heatmaps across severity levels, and
  Expected Calibration Error (ECE) heatmaps under perturbation (saved as both `.png` and `.pdf` for detailed reporting),
  plus a `RobustnessRunConfig.json` provenance echo and the returned results dictionary (`RobustnessResults.json`).
- **Usage:** Executes controlled corruptions (Gaussian noise, brightness shifts, JPEG compression, speckle noise, and
  contrast variations) across the configured severity levels on the test subset. The evaluation grid is fully
  configuration-driven through the optional `Robustness` section of `config.pytorch.yaml` (`Perturbations`,
  `SeverityLevels`, `MaxSamples`, `Subset`, and `Dpi`), and it utilizes a robust prediction callable that
  seamlessly handles diverse input formats (Tensor, NumPy, PIL) via
  `HMB.PyTorchHelper.EvaluateModelOnPerturbations`.

### 4. Cross-Experiment Statistical Analysis (`Phase8_CrossExperimentStatisticalAnalysis.py`)

- **Purpose:** Provides mathematical proof that performance differences across multiple random seeds are statistically
  significant, rather than due to random chance.
- **Output:** High-quality Raincloud, Box, and Violin plots (generated via
  `HMB.StatisticalAnalysisHelper.PlotMetrics`),
  alongside console-printed pairwise t-test results (comparing the baseline seed to subsequent seeds) with Cohen's *d*
  effect sizes.
- **Usage:** Aggregates a specified metric (e.g., `WeightedAccuracy`) from `TestEvaluationMetrics.json` files across all
  seed directories to validate reproducibility and statistical significance.

### 5. Representation Learning & Latent Space Analysis (`Phase6_RepresentationLearningEmbeddings.py`)

- **Purpose:** Proves that the model learns meaningful, linearly separable class clusters in the latent space, providing
  deep insights into feature representation and model decision boundaries.
- **Output:** `Embeddings.pkl` (raw feature vectors), `Embeddings_Metadata.csv` (true labels, predictions, and
  filenames), and comprehensive `tSNE_Analysis/` and `UMAP_Analysis/` directories. These directories contain interactive
  Plotly HTML files, static high-quality figures, cluster quality metrics (Silhouette, Davies-Bouldin,
  Calinski-Harabasz), misclassification highlighting, and centroid annotations.
- **Usage:** Extracts penultimate layer embeddings (automatically handling both ViT CLS tokens and CNN spatial
  averaging)   and utilizes `HMB.ExplainabilityHelper.TSNEFeaturesExplainability` and `UMAPFeaturesExplainability` to
  generate the advanced visualizations and statistical metrics.

### 6. Minority Class Precision-Recall Curves (`Phase7_MinorityClassPrecisionRecallCurves.py`)

- **Purpose:** Addresses class imbalance by evaluating the Area Under the Precision-Recall Curve (AUPRC) for
  underrepresented classes, which ROC-AUC can be overly optimistic about.
- **Output:** Highlighted Precision-Recall Curves (PRC) emphasizing minority classes (saved as both `.pdf` and `.png`),
  alongside console-printed overall Weighted and Macro F1 scores computed via
  `HMB.PerformanceMetrics.CalculatePerformanceMetrics`.
- **Usage:** Parses the `DetailedPredictions.csv` to compute and visualize per-class AUPRC, ensuring the model does not
  achieve high accuracy by simply ignoring rare classes.

### 7. Threshold Optimization Analysis (`Phase10_ThresholdOptimizationAnalysis.py`)

- **Purpose:** Turns the exported prediction probabilities into an actionable per-class operating point: one
  probability scale per class is tuned on the validation split (coordinate ascent over the
  `ThresholdAnalysis.ScaleGrid` grid, maximizing the configured `StatMetric`) and evaluated on the target split,
  typically lifting the recall of minority classes left behind by the argmax rule.
- **Output:** `ThresholdComparison.csv` (per-seed baseline versus tuned objective with the paired bootstrap
  improvement and its confidence interval), `ClasswiseMetrics.csv` (per-class precision/recall/F1 deltas),
  `ThresholdScales.csv`, `ThresholdAnalysisSummary.json`, the class-scale heatmap, the metric comparison bars,
  and the statistical plots of the improvement distributions (`HMB.StatisticalAnalysisHelper.PlotMetrics`).
- **Usage:** Loads the exported `ValDetailedPredictions.csv` and `TestDetailedPredictions.csv` tables of every seed
  run of the reference experiment; every knob comes from the optional `ThresholdAnalysis` section of
  `config.pytorch.yaml`.

### 8. Misclassification Stability Analysis (`Phase11_MisclassificationStabilityAnalysis.py`)

- **Purpose:** Characterizes the failure structure of the trained model - where it errs, how confident it is when
  it errs, and how stable the failures are across the seed runs - turning the exported detailed predictions into
  an auditable error report (persistent errors are prime XAI candidates for a follow-up `Phase3B` run).
- **Output:** `PerClassErrorRates.csv`, `ConfidenceAnalysis.csv` (mean confidence of correct versus errors, the
  overconfident-error rate, and the confidence separation AUC), `TopConfusedPairs.csv`, `SampleStability.csv`
  (per-sample error counts, the dominant predicted class, and the status), `ErrorStabilitySummary.json`, the
  per-class error-rate bars, the confidence distributions, the mean confusion heatmap, and the error-stability
  curve.
- **Usage:** Loads the exported `TestDetailedPredictions.csv` tables of every seed run of the reference experiment
  and aligns them by the exported sample indexes; every knob comes from the optional `ErrorStability` section of
  `config.pytorch.yaml`.

### 9. Ordinal Agreement Analysis (`Phase17_OrdinalAgreementAnalysis.py`)

For any dataset whose classes carry a meaningful order, the ordinal agreement analysis reads every exported
confusion matrix of the experiment grid and computes the quadratic weighted kappa, the linear weighted kappa,
and the unweighted Cohen kappa per run, aggregates them per experiment across the runs, and reports the ordinal
error-distance profile (the share of misclassifications at each ordinal distance and the mean absolute error
distance) plus the per-class ordinal drift (net upward/downward leakage shares). Optional percentile bootstrap
confidence intervals are available on every kappa (multinomial resampling of the confusion-matrix cells through
the `BootstrapSamples`/`BootstrapSeed`/`BootstrapConfidence` keys). The phase is fully task-agnostic: the class
order is inferred from the confusion-matrix headers or supplied explicitly through `OrdinalAgreement.ClassNames`,
and degenerate matrices are reported as not estimable instead of raising. Artifacts:
`OrdinalAgreementAnalysis/OrdinalAgreementRecords.json`, `OrdinalAgreementSummary.json`,
`OrdinalAgreementPerRun.csv`, and `OrdinalAgreementPerExperiment.csv`.

```bash
# Run the ordinal agreement analysis over every exported confusion matrix.
python Phase17_OrdinalAgreementAnalysis.py
```

## Model-Zoo Individual Experiments (`AltPhase1_ModelZooIndividualExperiments.py`)

The model-zoo layer (an alternative approach standing outside the numbered analysis sequence of Phase1 to Phase11)
answers the question "which architecture family is the best on my dataset?" with a fair,
leakage-free protocol: every configured architecture runs as its own complete individual experiment under the
identical shared training protocol, so the ranking reflects architecture quality rather than protocol differences.
The study **reuses the existing configuration** as its source of truth: the architecture list is the `ModelName`
key (StandardViT, T2TViT, HierarchicalViT, CLIPViT, SwinTransformer, SwinTransformerV2, DeiT, ConvNeXt, ConvNeXtV2,
MaxViT, BEiT, FastViT, EVA02, EVA02Large, ConvNeXtLargeCLIP, SwinTransformerLarge384, EfficientNetV2Large,
QuantumResNet, VisionKANModel, NeuralODEViTModel, SpikingViTModel, HypernetworkViTModel, LiquidSSMViTModel,
TestTimeEvolvingViTModel, TensorNetworkEntangledViTModel, DiffusionPriorEnergyViTModel, FractalResonanceViTModel,
TopologicalQuantumViTModel, HolographicInterferenceViTModel, and NeuromorphicLiquidStateViTModel), the shared seed
is the first `Seeds` entry, and the protocol is the existing training configuration unless a `ModelZoo` override is
set. Every model exports the **same interpretation bundle as the main pipeline** (the HMB confusion matrix, the HMB
ROC curves, the classification report, the CamelCase metrics JSON, and the detailed per-sample predictions) plus the
probability-level extras (per-class probabilities, the fusion input contract, reliability diagrams,
precision-recall curves, score distributions, misclassified samples, and the bootstrap ranking metrics).

The study folder follows the layout below; the fusion input contract is the per-sample `Predictions.csv`
(`Filename`, `True`, `Pred`, `Prob0..ProbK-1`) exported for the validation and test splits of every model.

```text
Results/ViT-ModelZoo_<Timestamp>/
 ├── StandardViT/                     (one complete individual experiment per model)
 │   ├── FinalModel.pt                (trained checkpoint from the main pipeline)
 │   ├── TrainingHistory.pdf/.csv     (training curves and the raw history)
 │   ├── ClassHistograms.png          (class distribution across splits)
 │   ├── ConfigUsed.yaml              (exact per-model configuration echo)
 │   ├── ZooRunReport.json            (probability-derived metrics + resource profile)
 │   ├── ResourceProfile.json         (timing, power, energy, CO2, phase timings)
 │   ├── ResourceLog.csv              (raw resource samples)
 │   ├── ExecutionLog.log             (the model's own execution log)
 │   ├── Val/  Test/                  (the SAME interpretation bundle as the main
 │   │     pipeline's evaluation step, plus the probability extras:
 │   │     ValCM/TestCM.png/.csv, Test_ROC.png, TestClassificationReport.txt,
 │   │     TestEvaluationMetrics.json, TestDetailedPredictions.csv,
 │   │     TestConfusionMatrixNormalized.png, TestPerClassMetrics.png/.csv,
 │   │     TestReliabilityDiagram.png, TestPrecisionRecallCurves.png,
 │   │     TestScoreDistributions.png, TestMisclassifiedSamples.csv,
 │   │     TestMetrics.json, Predictions.csv, Probabilities.npy,
 │   │     ConfusionMatrix.npy, EvaluationState.p)
 │   └── Train/                       (the main pipeline's own training artifacts)
 ├── ... (one folder per configured model)
 ├── Aggregated/
 │   ├── ModelZooRanking.csv          (ranked metrics + parameters + time + energy + bootstrap CIs)
 │   ├── ModelZooRanking.png          (ranking chart with the top-K highlight)
 │   ├── TopModels.json               (the resolved top-K selection for the fusion study)
 │   ├── ModelZooComparisons.json     (pairwise McNemar tests between all models)
 │   ├── ModelZooReport.json          (the complete study report)
 │   ├── ModelZooStatistics.json      (the statistical export)
 │   ├── ModelComparisonMatrix.png    (grouped per-metric comparison)
 │   └── ResourceProfileComparison.png (time-and-energy comparison across models)
 ├── execution.log                    (study-level persistent log)
 └── metadata.json                    (environment and study metadata)
```

## Top-K Fusion Study (`AltPhase2_TopKFusionStudy.py`)

The fusion layer (an alternative approach standing outside the numbered analysis sequence) consumes the top-K
members resolved by the model-zoo ranking (or an explicit `Fusion.Members` override) and fuses their per-sample
prediction probabilities with the six mechanisms listed above. The source zoo folder is resolved from
`Fusion.ZooFolder`, or discovered automatically as the newest `ViT-ModelZoo_<Timestamp>` study folder when the
key is left null. The study never re-trains any
backbone: it reads the persisted per-sample probabilities, so it runs in seconds on a CPU-only host. Member
alignment is verified by filename and label columns before any mechanism is fit, so the fusion is provably applied
to the same samples in the same order for every member.

```text
Results/ViT-ModelZoo-Fusion_<Timestamp>/
 ├── Train/<Mechanism>/               (fit curve, FusionState.p, learned parameters,
 │                                     weight and SE-gate figures, resource profile)
 ├── Val/<Mechanism>/                   (the same unified interpretation bundle as the
 │                                     main pipeline + the member probability table)
 ├── Test/<Mechanism>/                 (the same unified interpretation bundle as the
 │                                     main pipeline; TestMemberProbabilities.csv
 │                                     carries both the member and the fused
 │                                     probability columns)
 ├── Aggregated/
 │   ├── FusionComparison.csv          (members versus mechanisms comparison table)
 │   ├── FusionComparison.png          (comparison figure)
 │   ├── FusionReport.json             (complete report incl. BestMechanismBeatsBestMember)
 │   ├── FusionStatisticalTests.json   (McNemar + paired bootstrap vs. the best member)
 │   ├── MemberAgreementMatrix.png    (pairwise member prediction agreement)
 │   └── ResourceProfileComparison.png (time-and-energy comparison across mechanisms)
 ├── execution.log
 └── metadata.json
```

## Execution Timing & Power Consumption Monitoring

Every individual model experiment (`AltPhase1_ModelZooIndividualExperiments.py`) and every fusion mechanism
(`AltPhase2_TopKFusionStudy.py`) is wrapped by a background resource
monitor: it samples CPU utilization and RAM usage through `psutil`, reads the GPU power draw through NVML
(`nvidia-ml-py`, falling back to a torch-utilization estimate against the configured GPU TDP when NVML is
unavailable), integrates the power readings into energy in joules, and estimates the carbon-dioxide footprint from
the configured carbon intensity. The integrated profile lands in `ResourceProfile.json` with per-phase timings
(`Training`, `ProbabilityExport`, `Evaluation`, `Fit`), and the raw samples land in `ResourceLog.csv`. Configure
everything under `ResourceMonitoring` in `config.pytorch.yaml` (sampling interval, CPU/GPU TDP, carbon intensity,
file names) and disable globally with `ResourceMonitoring.Enabled: false`.

## Output Structure & Interpretation

Upon completion, results are organized hierarchically. When advanced analysis scripts are executed, additional
directories are populated:

```text
Results/
 ├── Exp-EVA02-AdamW-16-CrossEntropy/
 │   ├── Seed-42/
 │   │   ├── Train/
 │   │   │   └── ... (Training metrics and plots)
 │   │   ├── Val/
 │   │   │   └── ... (Validation metrics and plots)
 │   │   ├── Test/
 │   │   │   ├── TestClassificationReport.txt
 │   │   │   ├── TestCM.png
 │   │   │   ├── TestDetailedPredictions.csv
 │   │   │   └── TestEvaluationMetrics.json
 │   │   ├── Calibration/
 │   │   │   └── ReliabilityDiagram.pdf
 │   │   ├── Robustness/
 │   │   │   ├── RobustnessReport.json
 │   │   │   ├── AccuracyHeatmap.png
 │   │   │   └── EceHeatmap.png
 │   │   ├── Embeddings/
 │   │   │   ├── Embeddings.pkl
 │   │   │   ├── Embeddings_Metadata.csv
 │   │   │   ├── tSNE_Analysis/          # t-SNE plots and cluster metrics
 │   │   │   └── UMAP_Analysis/          # UMAP plots and cluster metrics
 │   │   ├── PRC_Analysis/
 │   │   │   ├── PrecisionRecallCurves.pdf
 │   │   │   └── PrecisionRecallCurves.png
 │   │   ├── EfficiencyProfiling/        
 │   │   │   ├── EVA02DetailedProfile.json
 │   │   │   └── EfficiencyDashboard.png
 │   │   ├── ThresholdAnalysis/         # Phase10: aggregated across all seeds
 │   │   │   ├── ThresholdComparison.csv
 │   │   │   ├── ClasswiseMetrics.csv
 │   │   │   ├── ThresholdScales.csv
 │   │   │   ├── ThresholdAnalysisSummary.json
 │   │   │   ├── ClassScaleHeatmap.png
 │   │   │   └── MetricComparisonBars.png
 │   │   ├── ErrorStabilityAnalysis/     # Phase11: aggregated across all seeds
 │   │   │   ├── PerClassErrorRates.csv
 │   │   │   ├── ConfidenceAnalysis.csv
 │   │   │   ├── TopConfusedPairs.csv
 │   │   │   ├── SampleStability.csv
 │   │   │   ├── ErrorStabilitySummary.json
 │   │   │   ├── MeanConfusionHeatmap.png
 │   │   │   ├── ConfidenceDistributions.png
 │   │   │   └── ErrorStabilityCurve.png
 │   │   ├── BestModel.pt                # The best model weights
 │   │   ├── ClassHistograms.png         # Class distribution across splits
 │   │   ├── ConfigUsed.yaml             # Exact configuration used
 │   │   └── TrainingHistory.png         # Loss and accuracy curves
 │   └── StatisticalAnalysis/            # Aggregated across all seeds
 │       ├── WeightedAccuracy_Raincloud.pdf
 │       ├── WeightedAccuracy_Boxplot.pdf
 │       └── WeightedAccuracy_Violin.pdf
 ├── ValResults.csv                      
 ├── TestResults.csv                     
 ├── AggregatedResultsSummary.csv        
 └── RawResults.csv                      
```

### Key Output Files

- `BestModel.pt`: The trained model state dictionary, ready for deployment.
- `DetailedPredictions.csv`: Contains per-image predictions, actual labels, and prediction probabilities for granular
  error analysis.
- `EvaluationMetrics.json`: A structured JSON containing all calculated mathematical metrics.
- `TrainingHistory.png`: Visual plots of training and validation loss/accuracy over epochs.
- `AggregatedResultsSummary.csv`: Consolidated mean ± standard deviation metrics across all random seeds for detailed
  reporting and statistical analysis.
- `Predictions.csv`: Per-sample prediction-probability table (Filename, True, Pred, Prob0..ProbK-1) exported with the
  unified interpretation bundle for every zoo model and every fusion mechanism; it is also the fusion input
  contract.
- `ResourceProfile.json` / `ResourceLog.csv`: Execution timing, power, energy, CO2 estimate, and per-phase timings
  of every individual model experiment and every fusion mechanism.
- `ModelZooRanking.csv` / `TopModels.json`: The probability-derived ranking of all architectures and the resolved
  top-K selection feeding the fusion study.
- `ThresholdComparison.csv` / `ThresholdAnalysisSummary.json`: The per-seed and aggregated baseline-versus-tuned
  threshold comparison of the Phase10 analysis, including the paired bootstrap improvement and the mean per-class
  scales.
- `SampleStability.csv` / `ErrorStabilitySummary.json`: The per-sample cross-seed stability table and the
  aggregated failure statistics of the Phase11 analysis (persistent errors, fluctuating samples, top confused
  pairs, and the confidence behavior).
- `FusionReport.json` / `FusionStatisticalTests.json`: The complete fusion comparison, the McNemar significance
  tests against the best member, and the explicit `BestMechanismBeatsBestMember` contribution flag.

## Example Console Output

```text
Starting Advanced Vision Architecture Classification and Analysis Pipeline
Using device: cuda
Data Directory: ...
Output Directory: ...
Preparing data loaders...
Found 6 classes: ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
Train samples: 2054
Val samples: 257
Test samples: 257
Data loaders ready.
Class histograms saved to ./Results/ClassHistograms.png
============================================================
Starting Experiment: Exp-Swin-Prodigy-64-Focal | Seed: 42
Output Directory: ./Results/Exp-Swin-Prodigy-64-Focal/Seed-42
============================================================
Epoch 1/500 - Train Loss: 0.9114 - Train Acc: 0.5971 - Val Loss: 0.8052 - Val Acc: 0.6119
  Saved new best model with validation loss = 0.8052
Epoch 2/500 - Train Loss: 0.7142 - Train Acc: 0.6850 - Val Loss: 0.5765 - Val Acc: 0.7761
  Saved new best model with validation loss = 0.5765
...
Epoch 12/500 - Train Loss: 0.8921 - Train Acc: 0.7812 - Val Loss: 0.9102 - Val Acc: 0.7150
  Early stopping triggered after 12 epochs. Best Val Loss: 0.3027
Training history plots saved to ./Results/TrainingHistory.png
Starting evaluation: savePlots=True | outputDir=./Results/Exp-Swin-Prodigy-64-Focal/Seed-42 | prefix=Test
Confusion matrix saved to ./Results/Exp-Swin-Prodigy-64-Focal/Seed-42/Test/TestCM.png
Pipeline Complete | Results saved to ./Results/Exp-Swin-Prodigy-64-Focal/Seed-42
============================================================
All experiments completed.
```

## Explainability & XAI Features

To ensure transparency and interpretability in medical and high-stakes image classification, the pipeline includes a
dedicated Explainable AI (XAI) module. This module utilizes Class Activation Mapping (CAM) techniques from
the [HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package) to visualize the regions of an image that
most significantly influence the model's predictions.

### Supported CAM Techniques

The integrated `CAMExplainerPyTorch` helper supports a comprehensive suite of attribution methods:

- **Gradient-based:** Grad-CAM, Grad-CAM++, XGrad-CAM, Layer-CAM, SmoothGrad-CAM++, Grad x Input.
- **Perturbation-based:** Occlusion, Ablation-CAM.
- **Activation-based:** Score-CAM, Eigen-CAM.
- **Other:** Saliency, SmoothGrad, Integrated Gradients, RISE, Feature Ablation, ViT Grad-CAM, ViT XGrad-CAM, ViT
  Eigen-CAM.

### XAI Execution Scripts

To facilitate model interpretability, the repository includes two dedicated standalone scripts for generating
Explainable AI visualizations.

#### 1. `Phase3A_PyTorchPretrainedViTXAI.py` (Batch Processing by Method)

**Description:**  
This script automates the generation of Class Activation Mapping (CAM) visualizations for a trained model across a
specified dataset split. It iterates through multiple attribution methods and saves the resulting heatmaps organized by
technique (e.g., separate outputs for Grad-CAM, SmoothGrad, etc.) using the `hmb-helpers` package.

**When to Use:**  
Use this script when you need to process an entire dataset split efficiently and want the XAI outputs organized by
technique. It is ideal for large-scale dataset analysis or when you need to extract raw masks and individual
visualizations separated by method.

**How to Use:**

1. Ensure you have a trained model checkpoint and a properly organized dataset.
2. Every setting of the XAI run comes from `config.pytorch.yaml` (the same file as the main pipeline): `DataDir`
   (the dataset root), `OutputDir` (locates the experiment folders), `TargetSplit` (the analyzed split), and
   `MaxImagesPerClass` (the per-class sample limit). The class names and the checkpoint are resolved automatically
   from the dataset folders and the experiment results, so no variables need to be edited inside the script.
3. Execute the script from your terminal:
   ```bash
   python Phase3A_PyTorchPretrainedViTXAI.py --config config.pytorch.yaml
   ```
4. The script will automatically load the model, sample up to `MaxImagesPerClass` images per class from the specified
   split, and generate comprehensive CAM overlays for all supported methods.

#### 2. `Phase3B_AdvancedXAIOnDataset.py` (Side-by-Side Visual Comparison)

**Description:**  
This script generates a **single, combined side-by-side figure** for each image, displaying the original image alongside
the XAI masks from all selected methods in a single grid row.

**When to Use:**  
Use this script when you need to visually compare how different XAI methods highlight the exact same image.
It is highly recommended for generating high-quality figures, presentation slides, or detailed case studies where direct
method-to-method comparison is required.

**How to Use:**

1. Ensure you have a trained model checkpoint and a properly organized dataset.
2. Every setting of the XAI run comes from `config.pytorch.yaml` (the same file as the main pipeline): `DataDir`
   (the dataset root), `OutputDir` (locates the experiment folders), `TargetSplit` (the analyzed split),
   `MaxImagesPerClass` (the per-class sample limit), and `ImageSize` (the effective input size). The class names,
   the checkpoint, and the selected methods are resolved automatically from the dataset folders and the experiment
   results, so no variables need to be edited inside the script.
3. Execute the script from your terminal:
   ```bash
   python Phase3B_AdvancedXAIOnDataset.py --config config.pytorch.yaml
   ```
4. The script will automatically load the model, sample images per class, and save high-resolution `.png` and `.pdf`
   figures containing the original image and all selected XAI overlays side-by-side.

## Appendix: Inference Example

Below is a formal example demonstrating how to load the trained model for standard inference, strictly adhering to the
repository's coding standards.

```python
# Import the torch module for deep learning operations.
import torch

# Import the torchvision transforms module for image preprocessing.
from torchvision import transforms

# Import the PIL Image module for image loading and manipulation.
from PIL import Image

# Import the standard vision transformer model from the pipeline module.
from Phase1_PyTorchPretrainedViTPipeline import StandardViT


# Define the inference function for making predictions on a single image.
def RunInference(
  modelPath: str,
  imagePath: str,
  numClasses: int,
) -> None:
  # Load the saved model weights from the specified file path.
  modelStateDict = torch.load(modelPath, map_location="cpu")

  # Initialize the standard vision transformer architecture with the correct number of classes.
  model = StandardViT(numClasses=numClasses)

  # Load the state dictionary into the initialized model architecture.
  model.load_state_dict(modelStateDict)

  # Set the model to evaluation mode to disable dropout and batch normalization updates.
  model.eval()

  # Check if the model is successfully initialized and ready for inference.
  if (model is not None):
    # Print a success message to the console indicating the model is loaded.
    print("Model loaded successfully.")

  # Define the image preprocessing transform pipeline.
  transformPipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
  ])

  # Load the input image from the specified file path.
  inputImage = Image.open(imagePath).convert("RGB")

  # Apply the preprocessing transform pipeline to the input image.
  processedImage = transformPipeline(inputImage)

  # Add a batch dimension to the processed image tensor.
  batchedImage = processedImage.unsqueeze(0)

  # Perform the forward pass to obtain the model predictions.
  with torch.no_grad():
    # Get the raw output logits from the model.
    outputLogits = model(batchedImage)

  # Apply the softmax function to convert logits to probabilities.
  probabilities = torch.softmax(outputLogits, dim=1)

  # Get the predicted class index with the highest probability.
  predictedClass = torch.argmax(probabilities, dim=1).item()

  # Print the final predicted class to the console.
  print(f"Predicted class index: {predictedClass}")
```

---

## Featured Projects

A curated selection of the author's other pinned repositories — the toolkits and platforms this pipeline's
ecosystem builds on:

- **[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package)**
  ([PyPI](https://pypi.org/project/hmb-helpers/) ·
  [Docs](https://hmb-helpers-package.readthedocs.io/en/latest/)) — well-tested Python utility modules for computer
  vision, deep learning, and
  text analytics; this pipeline's plotting, statistics, efficiency profiling, and XAI helpers come from it.
-
**[Statistical Inference for AI Experiments, Vol. 1](https://github.com/HossamBalaha/Statistical-Inference-AI-Experiments-Vol1)** —
the companion repository of the author's book *Foundations of Data and Assumption Checking*: production-ready helper
classes and
capstone case studies for rigorous ML validation.
-
**[The AI Starter Kit, Vol. 1](https://github.com/HossamBalaha/Machine-Learning-Deep-Learning-Mastery-Volume-1-Foundations-of-Machine-Learning)** —
*From Data to Models with Python*: hands-on machine learning and deep learning foundations in the same no-shortcuts
style.
- **[Praxam](https://github.com/HossamBalaha/Praxam)** — the browser & desktop polyglot IDE: Python first, plus 29+
  languages, with
  local-first execution, live variable inspection, and collaboration rooms.
- **[AnatoLab](https://github.com/HossamBalaha/AnatoLab)** — the browser & desktop 3D anatomy and physiology study
  environment with a
  real-body 3D atlas, live labs, quiz modes, and a zero-config classroom.

## Support This Work

Building and maintaining a production-grade research pipeline — the training grid, the 17-phase analysis suite,
the XAI battery, and this documentation — takes hundreds of hours. Sponsoring is **entirely optional**: the
pipeline stays free for academic, research, and non-commercial use whether you sponsor or not.

- **[Buy Me A Coffee ☕](https://www.buymeacoffee.com/hossammbalaha)** — the funding badge rides at the top of this
  README, the project
  site's support section, and `.github/FUNDING.yml` (GitHub's "Sponsor this project" button).
- **[Sponsor on GitHub 💜](https://github.com/sponsors/HossamBalaha)** — the platform-native sponsorship route.

Other ways to support: star the repository, report issues through the issue tracker (see
[UPDATES.md](UPDATES.md)), or cite the pipeline in your next paper using [CITATION.cff](CITATION.cff).

## License

This project follows an **Academic and Non-Commercial** licensing policy: the software is provided free of charge
for academic, research, and non-commercial purposes, and any commercial use, exploitation, or distribution requires
prior written permission from the copyright holder. The dedicated [LICENSE](LICENSE) file states the full terms, the
[CITATION.cff](CITATION.cff) file provides the machine-readable citation metadata, and the usage caveats are
summarized in the [DISCLAIMER](DISCLAIMER.md); the boundary between what the license gives and what it reserves is
stated in the
[IP_NOTICE](IP_NOTICE.md), and the known-issues and workarounds tracker is [UPDATES.md](UPDATES.md). For commercial
licensing
inquiries, please contact the author.

---

## 📬 Contact

This repository is prepared by `Hossam Magdy Balaha`. For any questions or inquiries, please contact me using the
contact information available on my CV at the following
link: [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

---
*Last Updated: December 2026*
