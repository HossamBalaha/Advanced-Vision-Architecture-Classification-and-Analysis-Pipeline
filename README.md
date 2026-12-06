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
  <a href="https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/">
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
- [Environment Setup](#environment-setup)
- [Dataset Organization](#dataset-organization)
- [Configuration Guide](#configuration-guide)
- [Execution Instructions](#execution-instructions)
- [Experimental Results](#experimental-results)
- [Advanced Features & Architectures](#advanced-features--architectures)
- [The Analysis Suite at a Glance](#the-analysis-suite-at-a-glance)
- [Explainability & XAI Features](#explainability--xai-features)
- [Execution Timing & Power Consumption Monitoring](#execution-timing--power-consumption-monitoring)
- [Featured Projects](#featured-projects)
- [Support This Work](#support-this-work)
- [License](#license)
- [Change Log](CHANGELOG.md) · [Architecture](ARCHITECTURE.md) · [Commands](Commands.md) · [Attribution](ATTRIBUTION.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Disclaimer](DISCLAIMER.md) · [Updates](UPDATES.md) · [IP Notice](IP_NOTICE.md) · [Citation](CITATION.cff)

---

## Introduction

This repository provides a robust, production-grade PyTorch pipeline for image classification utilizing advanced vision
architectures, including Vision Transformers (ViT), hybrid classical-quantum networks, and other state-of-the-art
architectures, including Kolmogorov-Arnold Networks (KANs), Neural Ordinary Differential Equations (Neural ODEs),
Spiking Neural Networks (SNNs), Hypernetworks, Liquid State Space Vision Transformers (LiquidSSM-ViT), Test-Time
Evolving Transformers (TTT-ViT), Tensor Network Entangled Vision Transformers (TNE-ViT), and Diffusion-Prior Energy
Vision Transformers (DiffEnergy-ViT). It is specifically designed to accommodate students and researchers, offering
an accessible yet highly configurable framework. The pipeline supports automatic dataset splitting, advanced data
preprocessing (including histopathology-specific augmentations), multiple cutting-edge models, modern optimizers,
comprehensive evaluation metrics, result aggregation utilities, integrated Explainable AI (XAI) capabilities, and
native Quantum Transfer Learning via PennyLane.

The numbered analysis sequence continues after the inference-efficiency profiling with further analysis phases built
on the exported artifacts of the existing experiments (threshold optimization, misclassification stability, ablation
decomposition, uncertainty decomposition, dataset cartography, selective prediction, ordinal agreement, and the
accuracy-efficiency Pareto fronts). The repository additionally ships the model-zoo and fusion layer for
architecture-selection studies as two alternative-approach scripts. All of these scripts are self-contained: the
engines live as functions inside the phase files (no `src/` or `utils/` directory is needed).

**Every phase, every configuration key, and every output artifact is documented in depth on the
[ReadTheDocs documentation](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/) — one
dedicated page per phase, a full configuration reference, and the results & outputs map.** See the
[Change Log](CHANGELOG.md) for the latest changes.

## Author Information

- **Author:** Hossam Magdy Balaha
- **Online CV:** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

## Documentation

- **ReadTheDocs documentation:**
  [advanced-vision-classification-and-analysis-pipeline.readthedocs.io](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/)
  — the guided onboarding path
  ([Getting Started](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/getting-started/)
  guide: environment, dataset layouts, first run, troubleshooting), the
  [Phase Inventory](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phases/)
  with **one dedicated page per phase** (what it does, when to run it, inputs, outputs, configuration keys), the
  complete [Configuration Reference](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/configuration/)
  (every key of `config.pytorch.yaml` described on a single page), and the
  [Results & Outputs](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/outputs/)
  artifact map. Built with Sphinx, MyST, and the Furo theme from this repository's `docs/` directory;
  `.readthedocs.yaml` wires the build and `docs/requirements.txt` pins the toolchain.
- **Project site on GitHub
  Pages:** [hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline](https://hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/) —
  the landing page with the pipeline overview, the phase guide, the author's featured projects, and the support page.
  Published automatically on every push to `master` that touches `docs/` or the README (see
  `.github/workflows/gh-pages.yml`).
- **Local documentation build:**

  ```bash
  # Install the pinned documentation toolchain.
  pip install -r docs/requirements.txt

  # Build the ReadTheDocs pages locally into _build/.
  sphinx-build -M html docs _build
  ```

The step-by-step execution sequence is in [Commands.md](Commands.md), the design view is in
[ARCHITECTURE.md](ARCHITECTURE.md), and the curated learning-resource library behind every technique lives on the
[Learning Resources](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/resources/)
documentation page.

## Environment Setup

### 1. Install Python

Navigate to [Python.org](https://www.python.org/downloads/) and download Python 3.9 or newer. **Critical for Windows
Users:** Ensure the checkbox labeled "Add Python to PATH" is selected during installation. **Alternative:**
Download [Anaconda](https://www.anaconda.com/download) for a pre-configured scientific environment.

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
searches. Create a file named `config.pytorch.yaml` in your working directory:

```yaml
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
Seeds: [ 42, 43, 44, 45, 46 ]
```

The highlights:

- `ModelName`, `Optimizer`, `LossFunction` accept lists — the script automatically iterates through all combinations,
  creating separate output directories for each experiment.
- `UseAmp` / `UseEma` / `UseMixup` toggle the advanced-training machinery (mixed precision, weight averaging,
  soft-target augmentation).
- `UseColorDeconvolution`, `UseBackgroundRemoval`, and `UseStainJitter` are the histopathology-specific preprocessing
  switches.
- `Seeds` drives the multi-trial statistical significance; `DataSplit` controls the automatic split.
- Every analysis phase owns one **optional** YAML section (`ThresholdAnalysis`, `ErrorStability`, `AblationEffect`,
  `UncertaintyDecomposition`, `DatasetCartography`, `SelectivePrediction`, `EfficiencyPareto`, `Robustness`,
  `OrdinalAgreement`, plus the alternative-study sections `ModelZoo`, `Fusion`, `Project`, `ResourceMonitoring`,
  `StatisticalValidation`, `Visualization`) whose keys all carry sensible defaults — any section can be omitted
  entirely.

**The complete reference — every key, its default, and its effect, each config described — lives on the
[Configuration Reference](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/configuration/)
documentation page.** Validate your configuration before the first run with `python scripts/VerifyConfig.py`.

## Execution Instructions

### 1. Run the Main Pipeline

```bash
# Execute the main pipeline script.
python Phase1_PyTorchPretrainedViTPipeline.py
```

*(Ensure your configuration file is named `config.pytorch.yaml` or specify it via `--config YourConfig.yaml`)*

### 2. Monitor Training

The script will print real-time training and validation metrics, automatically save the best model, and generate
visualizations upon completion.

### 3. Result Aggregation (For Multi-Seed Experiments)

```bash
# 1. Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py

# 2. Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

### 4. Execute Advanced Model Analysis (Optional but Recommended)

```bash
# Explainable AI (Grad-CAM, RISE, Integrated Gradients, and the full CAM suite).
python Phase3A_PyTorchPretrainedViTXAI.py
python Phase3B_AdvancedXAIOnDataset.py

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

# 14. Ordinal Agreement Analysis (weighted kappa family, error-distance profile).
python Phase17_OrdinalAgreementAnalysis.py

# A1. Model-Zoo Individual Experiments (top-K selection for the fusion study).
python AltPhase1_ModelZooIndividualExperiments.py

# A2. Top-K Fusion Study (six probability-level fusion mechanisms).
python AltPhase2_TopKFusionStudy.py
```

The full step-by-step terminal sequence (environment, dataset, configuration, every phase) is in
[Commands.md](Commands.md); the per-phase behavior — what each phase reads, writes, and needs — is documented on
the [ReadTheDocs phase pages](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phases/).

## Experimental Results

To demonstrate the robustness and generalization capabilities of the pipeline, the model was evaluated on
the [Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification/data)
available on Kaggle. This dataset comprises 6 distinct classes: cardboard, glass, metal, paper, plastic, and trash.
The model was tested on a held-out test set of 257 images. The pipeline achieved an overall **Accuracy of 93.39%**
and a **Macro F1-Score of 0.92**:

| Actual \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|--------------------|-----------|-------|-------|-------|---------|-------|
| **cardboard**      | 36        | 0     | 0     | 5     | 0       | 0     |
| **glass**          | 0         | 50    | 1     | 0     | 0       | 0     |
| **metal**          | 0         | 0     | 41    | 0     | 0       | 0     |
| **paper**          | 0         | 0     | 0     | 57    | 1       | 2     |
| **plastic**        | 0         | 2     | 1     | 0     | 42      | 4     |
| **trash**          | 0         | 1     | 0     | 0     | 0       | 14    |

- **Metal** and **Glass** exhibited near-perfect recall and precision; **Trash** achieved the lowest precision (0.70)
  given its visual variance, though it maintained a high recall (0.93).
- The full classification report, the analytical observations, the output-structure map, the key output files, and
  the example console run are on the
  [Results & Outputs](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/outputs/)
  documentation page.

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
- `VisionKANModel`: Kolmogorov-Arnold Network-based Vision Transformer replacing standard MLPs with learnable KAN
  layers.
- `NeuralODEViTModel`: Continuous-depth Vision Transformer modeling hidden state dynamics via Neural Ordinary
  Differential Equations.
- `SpikingViTModel`: Spiking Vision Transformer incorporating biologically plausible Leaky Integrate-and-Fire neurons.
- `HypernetworkViTModel`: Hypernetwork-based Vision Transformer utilizing a secondary network to dynamically generate
  primary model weights.
- `LiquidSSMViTModel`: Liquid State Space Vision Transformer merging Liquid Time-Constant ODEs with linear-time State
  Space Models.
- `TestTimeEvolvingViTModel`: Test-Time Evolving Transformer with a self-supervised auxiliary head for continuous
  feature adaptation during inference.
- `TensorNetworkEntangledViTModel`: Tensor Network Entangled Vision Transformer replacing standard attention with
  Matrix Product States for exponential parameter compression.
- `DiffusionPriorEnergyViTModel`: Diffusion-Prior Energy Vision Transformer utilizing Energy-Based Models for
  out-of-distribution detection.
- `FractalResonanceViTModel`: Fractal-Resonance Vision Transformer utilizing harmonic resonance and fractal
  dimensionality for multi-scale feature extraction.
- `TopologicalQuantumViTModel`: Topological Quantum Vision Transformer computing attention weights based on persistent
  homology and Betti numbers.
- `HolographicInterferenceViTModel`: Holographic Interference Vision Transformer encoding spatial features as phase and
  amplitude holograms.
- `NeuromorphicLiquidStateViTModel`: Neuromorphic Liquid State Machine combining reservoir computing with spiking
  dynamics.

**Pretrained Weight Transfer for Custom Models:** All custom from-scratch architectures support partial ImageNet
pretrained weight transfer (`UsePretrainedCustomModels` + `PretrainedModelName`): the patch embedding, class token,
positional encoding, layer normalization, and classification head are initialized from a pretrained ViT-Base model,
while the custom architectural blocks remain randomly initialized.

### Advanced Optimizers

- **Standard:** Adam, AdamW, SGD, RMSprop, RAdam.
- **Next-Generation:** `Lion` (EvoLved Sign Momentum), `Prodigy` (auto-tuned learning rate), `ScheduleFreeAdamW`
  (schedule-free optimization), `Sophia` (second-order curvature; implemented natively to avoid package conflicts).

### Comprehensive Evaluation Metrics

The pipeline automatically calculates and exports: confusion matrices (visual and CSV), ROC curves and AUC-ROC,
classification reports (precision, recall, F1), and macro/micro/weighted averages for precision, recall, F1,
accuracy, specificity, balanced accuracy (BAC), Matthews Correlation Coefficient (MCC), Youden's Index, and
Yule's Q.

## The Analysis Suite at a Glance

The pipeline includes dedicated scripts for comprehensive model evaluation beyond standard accuracy — statistical
rigor, robustness, and deep interpretability for research and production environments. **Each phase has its own
dedicated documentation page** on
[ReadTheDocs](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phases/):

| Phase                                                                                                           | Purpose                            | Output highlights                                         |
|-----------------------------------------------------------------------------------------------------------------|------------------------------------|-----------------------------------------------------------|
| [Phase 3A/3B](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-03a/) | Explainable AI (18 CAM techniques) | Per-method heatmaps; side-by-side comparison figures      |
| [Phase 4](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-04/)      | Calibration analysis               | ECE, reliability diagrams                                 |
| [Phase 5](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-05/)      | Robustness & perturbations         | mCE, accuracy/ECE heatmaps across severity levels         |
| [Phase 6](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-06/)      | Representation learning            | t-SNE/UMAP embeddings, cluster quality indices            |
| [Phase 7](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-07/)      | Minority-class precision-recall    | Per-class AUPRC with minority highlighting                |
| [Phase 8](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-08/)      | Cross-experiment statistics        | Raincloud/box/violin plots, paired tests with Cohen's *d* |
| [Phase 9](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-09/)      | Inference efficiency profiling     | Pareto fronts, latency, GFLOPs, memory profiles           |
| [Phase 10](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-10/)     | Threshold optimization             | Per-class scales, bootstrap improvement CIs               |
| [Phase 11](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-11/)     | Misclassification stability        | Error rates, top confused pairs, cross-seed stability     |
| [Phase 12](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-12/)     | Ablation decomposition             | Matched-pair factor effects, forest plots                 |
| [Phase 13](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-13/)     | Uncertainty decomposition          | Aleatoric vs epistemic split, separation AUC              |
| [Phase 14](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-14/)     | Dataset cartography                | Learnability regions, label-noise candidates              |
| [Phase 15](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-15/)     | Selective prediction               | Risk-coverage curves, AURC/E-AURC                         |
| [Phase 16](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-16/)     | Accuracy-efficiency Pareto         | Validated latency, recounted GFLOPs, trade-off fronts     |
| [Phase 17](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-17/)     | Ordinal agreement                  | Weighted kappa family, error-distance profile             |
| [Alt 1](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/alt-phase-01/)    | Model-zoo study                    | Fair per-architecture ranking, McNemar tests, top-K       |
| [Alt 2](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/alt-phase-02/)    | Top-K fusion                       | Six fusion mechanisms, `BestMechanismBeatsBestMember`     |

## Explainability & XAI Features

To ensure transparency and interpretability in medical and high-stakes image classification, the pipeline includes a
dedicated Explainable AI (XAI) module built on the Class Activation Mapping (CAM) techniques of the
[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package):

- **Gradient-based:** Grad-CAM, Grad-CAM++, XGrad-CAM, Layer-CAM, SmoothGrad-CAM++, Grad x Input.
- **Perturbation-based:** Occlusion, Ablation-CAM.
- **Activation-based:** Score-CAM, Eigen-CAM.
- **Other:** Saliency, SmoothGrad, Integrated Gradients, RISE, Feature Ablation, ViT Grad-CAM, ViT XGrad-CAM, ViT
  Eigen-CAM.

**`Phase3A_PyTorchPretrainedViTXAI.py`** batch-processes a dataset split organized by technique (raw masks and
per-method visualizations); **`Phase3B_AdvancedXAIOnDataset.py`** renders the side-by-side figure of the original image
and every selected method on the same grid row (high-resolution `.png` and `.pdf`, ideal for case studies). Every
setting comes from `config.pytorch.yaml` (`TargetSplit`, `MaxImagesPerClass`, `ImageSize`,
`SpecificCheckpointPath`) — see the
[Phase 3A](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-03a/) and
[Phase 3B](https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/en/latest/phase-03b/)
documentation pages.

## Execution Timing & Power Consumption Monitoring

Every individual model experiment (`AltPhase1`) and every fusion mechanism (`AltPhase2`) is wrapped by a background
resource monitor: it samples CPU utilization and RAM usage through `psutil`, reads the GPU power draw through NVML
(`nvidia-ml-py`, falling back to a torch-utilization estimate against the configured GPU TDP), integrates the power
readings into energy in joules, and estimates the carbon-dioxide footprint from the configured carbon intensity. The
integrated profile lands in `ResourceProfile.json` with per-phase timings; the raw samples land in
`ResourceLog.csv`. Configure everything under `ResourceMonitoring` in `config.pytorch.yaml` and disable globally with
`ResourceMonitoring.Enabled: false`.

## Featured Projects

A curated selection of the author's other pinned repositories — the toolkits and platforms this pipeline's
ecosystem builds on:

- **[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package)**
  ([PyPI](https://pypi.org/project/hmb-helpers/) ·
  [Docs](https://hmb-helpers-package.readthedocs.io/en/latest/)) — well-tested Python utility modules for computer
  vision, deep learning, and text analytics; this pipeline's plotting, statistics, efficiency profiling, and XAI
  helpers come from it.
-
**[Statistical Inference for AI Experiments, Vol. 1](https://github.com/HossamBalaha/Statistical-Inference-AI-Experiments-Vol1)** —
the companion repository of the author's book *Foundations of Data and Assumption Checking*: production-ready helper
classes and capstone case studies for rigorous ML validation.
-
**[The AI Starter Kit, Vol. 1](https://github.com/HossamBalaha/Machine-Learning-Deep-Learning-Mastery-Volume-1-Foundations-of-Machine-Learning)** —
*From Data to Models with Python*: hands-on machine learning and deep learning foundations in the same no-shortcuts
style.
- **[Praxam](https://github.com/HossamBalaha/Praxam)** — the browser & desktop polyglot IDE: Python first, plus 29+
  languages, with local-first execution, live variable inspection, and collaboration rooms.
- **[AnatoLab](https://github.com/HossamBalaha/AnatoLab)** — the browser & desktop 3D anatomy and physiology study
  environment with a real-body 3D atlas, live labs, quiz modes, and a zero-config classroom.

## Support This Work

Building and maintaining a production-grade research pipeline — the training grid, the 17-phase analysis suite,
the XAI battery, and this documentation — takes hundreds of hours. Sponsoring is **entirely optional**: the
pipeline stays free for academic, research, and non-commercial use whether you sponsor or not.

- **[Buy Me A Coffee ☕](https://www.buymeacoffee.com/hossammbalaha)** — the funding badge rides at the top of this
  README, the project site's support section, and `.github/FUNDING.yml` (GitHub's "Sponsor this project" button).
- **[Sponsor on GitHub 💜](https://github.com/sponsors/HossamBalaha)** — the platform-native sponsorship route.

Other ways to support: star the repository, report issues through the issue tracker (see
[UPDATES.md](UPDATES.md)), or cite the pipeline in your next paper using [CITATION.cff](CITATION.cff).

## License

This project follows an **Academic and Non-Commercial** licensing policy: the software is provided free of charge
for academic, research, and non-commercial purposes, and any commercial use, exploitation, or distribution requires
prior written permission from the copyright holder. The dedicated [LICENSE](LICENSE) file states the full terms, the
[CITATION.cff](CITATION.cff) file provides the machine-readable citation metadata, and the usage caveats are
summarized in the [DISCLAIMER](DISCLAIMER.md); the boundary between what the license gives and what it reserves is
stated in the [IP_NOTICE](IP_NOTICE.md), and the known-issues and workarounds tracker is [UPDATES.md](UPDATES.md).
For commercial licensing inquiries, please contact the author.

---

## 📬 Contact

This repository is prepared by `Hossam Magdy Balaha`. For any questions or inquiries, please contact me using the
contact information available on my CV at the following
link: [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

---
*Last Updated: December 2026*
