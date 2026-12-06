# Configuration Reference

Every phase reads the same **`config.pytorch.yaml`** through the single optional `--config` argument — one
configuration file is the source of truth for the training grid, the analysis grids, and the alternative
studies. This page describes **every key** of that file, its default, and its effect.

```{note} One file, optional sections
Training keys live at the top level; every analysis phase owns one optional YAML section whose keys all carry
sensible defaults, so **any section can be omitted entirely** and the phase still runs with its defaults. A new
behavior always lands behind a new key with a sensible default inside the owning phase's section — the contract
documented in `CONTRIBUTING.md` and enforced in review.
```

```{contents} Sections
:depth: 1
:local:
```

## Data and output paths

| Key         | Default                              | Description                                                                                                      |
|-------------|--------------------------------------|------------------------------------------------------------------------------------------------------------------|
| `DataDir`   | `"/path/to/dataset/root"`            | The root directory of your dataset — class subfolders, or a pre-split `train`/`val`/`test` layout.               |
| `OutputDir` | `"/path/to/experiments/folder/Exp-"` | The directory receiving the results, models, and logs. Add `Exp-` at the end to store on the `Exp-XXXXX` format. |

## Experiment grid

| Key            | Default                                                                   | Description                                                                                                                                                                                                                                                                                                                                                    |
|----------------|---------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ModelName`    | `["DeiT", "FastViT", "SwinTransformerV2", "ConvNeXtV2", "QuantumResNet"]` | The architecture list. Passing a list runs every combination — separate output directories per experiment. Accepts all 30+ options (see below).                                                                                                                                                                                                                |
| `Optimizer`    | `["AdamW", "Prodigy", "Lion"]`                                            | The optimizer list: `"Adam"`, `"AdamW"`, `"SGD"`, `"RMSprop"`, `"RAdam"`, `"Lion"`, `"Prodigy"`, `"ScheduleFreeAdamW"`, `"Sophia"`.                                                                                                                                                                                                                            |
| `LossFunction` | `["CrossEntropy"]`                                                        | The loss list: `"CrossEntropy"`, `"Focal"`, `"LabelSmoothing"`. **When `UseMixup` is enabled**, batches carry soft mixed targets and the soft-target Mixup objective is applied — the loss selected here is then not exercised by any batch and stays a recorded configuration artifact. Set `UseMixup: false` to actually train with Focal or LabelSmoothing. |
| `Seeds`        | `[42, 43, 44, 45, 46]`                                                    | The random-seed list for multi-trial execution ensuring statistical significance. Five seeds by default.                                                                                                                                                                                                                                                       |

**The 30+ architecture options for `ModelName`:** `StandardViT`, `T2TViT`, `HierarchicalViT`, `CLIPViT`,
`SwinTransformer`, `SwinTransformerV2`, `DeiT`, `ConvNeXt`, `ConvNeXtV2`, `MaxViT`, `BEiT`, `FastViT`, `EVA02`,
`EVA02Large`, `ConvNeXtLargeCLIP`, `SwinTransformerLarge384`, `EfficientNetV2Large`, `QuantumResNet`,
`VisionKANModel`, `NeuralODEViTModel`, `SpikingViTModel`, `HypernetworkViTModel`, `LiquidSSMViTModel`,
`TestTimeEvolvingViTModel`, `TensorNetworkEntangledViTModel`, `DiffusionPriorEnergyViTModel`,
`FractalResonanceViTModel`, `TopologicalQuantumViTModel`, `HolographicInterferenceViTModel`,
`NeuromorphicLiquidStateViTModel`.

## Pretrained weight transfer for custom models

| Key                         | Default                  | Description                                                                                                                                                                                                                                                                                                                                                                                                      |
|-----------------------------|--------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `UsePretrainedCustomModels` | `true`                   | Enable loading pretrained ImageNet weights into the custom from-scratch architectures (the KAN, ODE, Spiking, and other experimental families). Compatible layers — the patch embedding, class token, positional encoding, layer normalization, and classification head — are initialized from a pretrained ViT-Base while the custom blocks remain randomly initialized; a significant boost on small datasets. |
| `PretrainedModelName`       | `"vit_base_patch16_224"` | The `timm` model name used as the weight source. Examples: `vit_base_patch16_224`, `vit_large_patch16_224`, `vit_base_patch32_224`, `vit_base_patch16_384`, `vit_large_patch16_384`, `vit_base_patch16_224_in21k`, `vit_large_patch16_224_in21k`, `vit_huge_patch14_224_in21k`, `deit_base_patch16_224`, `deit3_large_patch16_224_in21ft1k`.                                                                     |

## Training hyperparameters

| Key            | Default  | Description                                                                                                                                                                             |
|----------------|----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `LearningRate` | `0.0001` | The initial learning rate. Ignored by `"Prodigy"` (it auto-tunes it). `0.0001` suits large datasets and models; `0.00001` suits most tasks; `0.000001` suits small datasets and models. |
| `Scheduler`    | `"None"` | The learning-rate scheduler: `"None"`, `"CosineWarmup"`, `"ReduceLROnPlateau"`.                                                                                                         |
| `ImageSize`    | `224`    | The input image size (height and width) during preprocessing. 224 is strongly recommended for CLIP, Swin, and the new SOTA models.                                                      |
| `BatchSize`    | `64`     | The number of samples per batch.                                                                                                                                                        |
| `NumEpochs`    | `1`      | The maximum number of training epochs.                                                                                                                                                  |
| `Patience`     | `25`     | The early-stopping patience — epochs without improvement before stopping.                                                                                                               |

## Advanced training features

| Key                 | Default | Description                                                                                                                                                                 |
|---------------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `UseAmp`            | `true`  | Enable Automatic Mixed Precision — roughly halves memory and accelerates training.                                                                                          |
| `AccumulationSteps` | `1`     | The number of steps to accumulate gradients before updating weights (simulates a larger batch). 1 = no accumulation; 2+ recommended for large models or limited GPU memory. |
| `UseEma`            | `true`  | Enable the Exponential Moving Average of the model weights for smoother weights and better generalization.                                                                  |
| `UseMixup`          | `true`  | Enable the MixUp / CutMix soft-target augmentation (see the `LossFunction` note above).                                                                                     |
| `MixupAlpha`        | `0.2`   | The MixUp alpha parameter (higher means more mixing).                                                                                                                       |
| `CutmixAlpha`       | `1.0`   | The CutMix alpha parameter.                                                                                                                                                 |
| `LabelSmoothing`    | `0.1`   | The label-smoothing value (0.0–1.0) — used by the `"LabelSmoothing"` loss and implicitly by MixUp.                                                                          |

## Pipeline control parameters

| Key                    | Default          | Description                                                                                                             |
|------------------------|------------------|-------------------------------------------------------------------------------------------------------------------------|
| `JudgeBy`              | `"val_accuracy"` | The criterion judging the best model for checkpointing and early stopping: `"val_loss"`, `"val_accuracy"`, or `"both"`. |
| `SaveEvery`            | `null`           | Save a checkpoint every N epochs; `null` disables periodic saving (only the best-model checkpoint is kept).             |
| `MaxGradNorm`          | `null`           | The maximum gradient norm for clipping (prevents exploding gradients); `null` disables clipping.                        |
| `ResumeFromCheckpoint` | `false`          | If `true`, automatically resume training from the latest saved checkpoint in the output directory when it exists.       |

## Data augmentation & preprocessing

| Key                     | Default | Description                                                                                                         |
|-------------------------|---------|---------------------------------------------------------------------------------------------------------------------|
| `UseAugmentation`       | `true`  | Apply the standard training augmentations (random flips, rotations, color jitter).                                  |
| `UseStainJitter`        | `false` | Histopathology option: stochastic H&E stain variation for stain-agnostic training.                                  |
| `UseBackgroundRemoval`  | `false` | Histopathology option: mask out the white background via Otsu's thresholding.                                       |
| `UseColorDeconvolution` | `false` | Histopathology option: digitally separate the Hematoxylin and Eosin stains — highly beneficial for medical imaging. |

## Experiment management

| Key               | Default           | Description                                                                                                                          |
|-------------------|-------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `Device`          | `"cuda"`          | The computation device preference: `"auto"`, `"cpu"`, or `"cuda"`.                                                                   |
| `DataSplit.Ratio` | `[0.8, 0.1, 0.1]` | The train/validation/test ratio of the automatic split (must sum to 1.0), applied when the dataset root contains only class folders. |
| `DataSplit.Seed`  | `1337`            | The seed of the automatic split (which images land in each split).                                                                   |

The `DataSplit` section is ignored whenever the dataset already provides `train`/`val`/`test` folders — the
existing splits are used directly.

## Topological Wasserstein loss

> These parameters are **inactive in the current version until further notice** — the keys remain for
> forward-compatibility documentation.

| Key                      | Default | Description                                                                                                                                                                                                 |
|--------------------------|---------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `UseTopoWassersteinLoss` | `false` | Enables the novel Topological Wasserstein Loss for single-resolution histopathology — feature-space distributional alignment plus spatial constraints.                                                      |
| `Epsilon`                | `0.1`   | The entropic regularization of the Sinkhorn algorithm. Lower (0.01) enforces stricter optimal transport but may destabilize numerically; higher (0.5) smooths the transport plan but weakens the alignment. |
| `LambdaTopo`             | `0.1`   | The weighting factor of the topological spatial penalty (persistent-homology-inspired constraint).                                                                                                          |
| `LambdaContrastive`      | `0.1`   | The weighting factor of the contrastive Wasserstein loss against the class prototypes.                                                                                                                      |

## Shared analysis keys (Phases 3–16)

The XAI phases, the calibration, the robustness, the embedding, the precision-recall, the cross-experiment
statistical, the inference-efficiency, the threshold-optimization, the misclassification-stability, the
ablation-effect, the uncertainty-decomposition, the dataset-cartography, the selective-prediction, and the
accuracy-efficiency Pareto analyses all read these shared keys:

| Key                         | Default         | Description                                                                                                                  |
|-----------------------------|-----------------|------------------------------------------------------------------------------------------------------------------------------|
| `TargetSplit`               | `"test"`        | The split used for the analysis: `"train"`, `"val"`, or `"test"`.                                                            |
| `SpecificCheckpointPath`    | `null`          | A path to a specific model checkpoint; `null` uses the best checkpoint from training.                                        |
| `MaxImagesPerClass`         | `5`             | The per-class sample limit of the XAI interpretation set (Phase 3A/3B).                                                      |
| `StatMetric`                | `"Weighted F1"` | The metric used for analysis and for resolving the reference experiment (the `StatMetric`-best record of the `TargetSplit`). |
| `CrossStatBootstrap`        | `true`          | Bootstrap the test set to generate a per-seed metric distribution (Phase 8).                                                 |
| `CrossStatBootstrapSamples` | `1000`          | The number of bootstrap resamples drawn per seed.                                                                            |
| `CrossStatBootstrapSeed`    | `42`            | The seed controlling the bootstrap resampling (shared across seeds for pairing).                                             |
| `CrossStatAlpha`            | `0.05`          | The significance level of the confidence intervals and hypothesis testing.                                                   |
| `CrossStatPredictionFile`   | `null`          | An optional explicit prediction filename inside the split folder; `null` auto-detects the common prediction files.           |

## `ThresholdAnalysis` — Phase 10

| Key                      | Default                            | Description                                                                                                                                                                    |
|--------------------------|------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `TuningSplit`            | `"val"`                            | The split whose detailed predictions tune the per-class scales.                                                                                                                |
| `ScaleGrid`              | `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0]` | The candidate scale grid searched per class by the coordinate ascent. 1.0 is the argmax baseline; below 1.0 suppresses a class, above boosts it — useful for minority classes. |
| `CoordinateAscentPasses` | `2`                                | The number of full coordinate-ascent sweeps (stops early when converged).                                                                                                      |
| `BootstrapSamples`       | `1000`                             | The number of paired bootstrap resamples of the test improvement.                                                                                                              |
| `BootstrapSeed`          | `42`                               | The seed controlling the bootstrap resampling.                                                                                                                                 |
| `Dpi`                    | `720`                              | The figure resolution of the exported figures.                                                                                                                                 |

## `ErrorStability` — Phase 11

| Key                   | Default | Description                                                                                                               |
|-----------------------|---------|---------------------------------------------------------------------------------------------------------------------------|
| `ConfidenceThreshold` | `0.9`   | The confidence level (maximum predicted probability) above which a misclassified sample counts as an overconfident error. |
| `TopConfusedPairs`    | `10`    | The number of top confused class pairs reported from the mean confusion matrix.                                           |
| `Dpi`                 | `720`   | The figure resolution of the exported figures.                                                                            |

## `AblationEffect` — Phase 12

| Key                | Default                                                       | Description                                                                                                                                                                                                            |
|--------------------|---------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Factors`          | `["ModelName", "OptimizerName", "BatchSize", "LossFunction"]` | The experiment-grid factors studied by the decomposition (the columns of `RawResults.csv` Phase2B builds from the experiment names).                                                                                   |
| `MinSeedsForCI`    | `2`                                                           | The minimum number of shared seed runs a comparison needs for a bootstrap confidence interval — comparisons with fewer shared seeds keep their mean delta but are reported without a CI and never flagged significant. |
| `BootstrapSamples` | `1000`                                                        | The number of bootstrap resamples of the mean paired deltas.                                                                                                                                                           |
| `BootstrapSeed`    | `42`                                                          | The seed controlling the bootstrap resampling.                                                                                                                                                                         |
| `Dpi`              | `720`                                                         | The figure resolution of the exported figures.                                                                                                                                                                         |

## `UncertaintyDecomposition` — Phase 13

| Key                   | Default | Description                                                                 |
|-----------------------|---------|-----------------------------------------------------------------------------|
| `TopUncertainSamples` | `20`    | The number of most epistemically uncertain samples exported in the summary. |
| `Dpi`                 | `720`   | The figure resolution of the exported figures.                              |

## `DatasetCartography` — Phase 14

| Key              | Default | Description                                                                               |
|------------------|---------|-------------------------------------------------------------------------------------------|
| `HighConfidence` | `0.9`   | The mean-confidence boundary of the easy-to-learn region.                                 |
| `LowConfidence`  | `0.5`   | The mean-confidence boundary of the hard-to-learn region.                                 |
| `StdThreshold`   | `0.1`   | The confidence-spread boundary separating the ambiguous region.                           |
| `MinAgreement`   | `0.8`   | The minimum fraction of seed runs agreeing on the wrong class of a label-noise candidate. |
| `TopCandidates`  | `25`    | The number of label-noise candidates exported for manual review.                          |
| `ConfidenceBins` | `10`    | The number of confidence bins of the correctness profile.                                 |
| `Dpi`            | `720`   | The figure resolution of the exported figures.                                            |

## `SelectivePrediction` — Phase 15

| Key                | Default              | Description                                               |
|--------------------|----------------------|-----------------------------------------------------------|
| `TargetAccuracies` | `[0.99, 0.95, 0.90]` | The target accuracies whose minimal coverage is resolved. |
| `Dpi`              | `720`                | The figure resolution of the exported figures.            |

## `EfficiencyPareto` — Phase 16

| Key                        | Default                                                                 | Description                                                                                                                                                                                                                          |
|----------------------------|-------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Dimensions`               | `["AverageLatencyMs", "TotalGFLOPs", "ParameterCount", "PeakMemoryMb"]` | The efficiency dimensions of the Pareto fronts (columns of the profiling outputs; a larger `InferenceSamplesPerSec` is better so it is not a Pareto-minimized cost).                                                                 |
| `LatencyWarmupIterations`  | `10`                                                                    | The warmup forward passes of the local latency re-measurement backing up the HMB micro-benchmark whenever it returns an invalid latency (zero or non-finite — observed on SwinTransformerV2).                                        |
| `LatencyMeasureIterations` | `100`                                                                   | The timed forward passes of the local latency re-measurement.                                                                                                                                                                        |
| `RecountGFLOPs`            | `true`                                                                  | Recount the inference GFLOPs with the attention-aware PyTorch flop counter (multiply-accumulate convention — restores the literature-comparable cost of the transformer architectures; the raw HMB value stays in `HmbTotalGFLOPs`). |
| `Dpi`                      | `720`                                                                   | The figure resolution of the exported figures.                                                                                                                                                                                       |

## `Robustness` — Phase 5

| Key              | Default                                                     | Description                                                                                                                                                                                                                          |
|------------------|-------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Perturbations`  | `["gaussian", "brightness", "jpeg", "speckle", "contrast"]` | The perturbation families evaluated (offered by the HMB helper).                                                                                                                                                                     |
| `SeverityLevels` | `[0.1, 0.2, 0.3, 0.4, 0.5]`                                 | The severity levels evaluated per perturbation family.                                                                                                                                                                               |
| `MaxSamples`     | `200`                                                       | The maximum number of samples evaluated per perturbation family.                                                                                                                                                                     |
| `Subset`         | `"test"`                                                    | The data split evaluated by the analysis.                                                                                                                                                                                            |
| `SamplingMode`   | `"enumerated"`                                              | `"enumerated"` keeps the first `MaxSamples`/numClasses files of each class directory in enumeration order; `"stratified"` stages a class-balanced, seeded random subset with the selection manifest persisted next to the artifacts. |
| `SamplingSeed`   | `42`                                                        | The seed of the stratified random draw (used by `"stratified"` mode only).                                                                                                                                                           |
| `Dpi`            | `720`                                                       | The figure resolution of the robustness figures.                                                                                                                                                                                     |

## `OrdinalAgreement` — Phase 17

| Key                   | Default  | Description                                                                                                                         |
|-----------------------|----------|-------------------------------------------------------------------------------------------------------------------------------------|
| `Split`               | `"test"` | The split whose exported confusion matrices are analyzed (any `<Split>CM.csv` of the run directories).                              |
| `ClassNames`          | `null`   | An explicit ordered class list (e.g., `["0", "1+", "2+", "3+"]`); `null` infers the order from the confusion-matrix column headers. |
| `BootstrapSamples`    | `1000`   | The bootstrap resample count for the kappa confidence intervals (0 disables).                                                       |
| `BootstrapSeed`       | `42`     | The seed shared by the bootstrap resampling.                                                                                        |
| `BootstrapConfidence` | `0.95`   | The bootstrap coverage probability of the reported intervals.                                                                       |

## `Project` — shared by the alternative studies

| Key           | Default | Description                                                                                                                                                                                                            |
|---------------|---------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ResultsRoot` | `null`  | The root directory receiving the `ViT-ModelZoo_<Timestamp>` and `ViT-ModelZoo-Fusion_<Timestamp>` study folders. `null` places the studies next to the main pipeline's experiment folders (the parent of `OutputDir`). |

## `ModelZoo` — Alternative Study 1

The section **reuses the existing configuration** as its source of truth — the architectures come from
`ModelName`, the shared seed from the first `Seeds` entry, and the protocol from the existing training keys.
Every key below only overrides the inherited values when set; leave `null`/empty to inherit.

| Key               | Default         | Description                                                                                                                                                                                 |
|-------------------|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Models`          | `[]`            | The architectures of the study; empty inherits the existing `ModelName` list.                                                                                                               |
| `SelectionMetric` | `"TestMacroF1"` | The ranking metric ordering the finished models and picking the top-K — computed from the exported per-sample prediction probabilities. One of `TestMacroF1`, `TestAccuracy`, `TestRocAuc`. |
| `TopK`            | `3`             | The number of top models selected for the fusion study.                                                                                                                                     |
| `Seed`            | `null`          | The optional shared trial seed overriding the first `Seeds` entry.                                                                                                                          |
| `OptimizerName`   | `null`          | The optional shared-protocol overrides applied identically to every zoo model.                                                                                                              |
| `LossFunction`    | `null`          | As above.                                                                                                                                                                                   |
| `NumEpochs`       | `null`          | As above.                                                                                                                                                                                   |
| `BatchSize`       | `null`          | As above.                                                                                                                                                                                   |
| `ImageSize`       | `null`          | As above.                                                                                                                                                                                   |
| `LearningRate`    | `null`          | As above.                                                                                                                                                                                   |
| `Patience`        | `null`          | As above.                                                                                                                                                                                   |
| `Scheduler`       | `null`          | As above.                                                                                                                                                                                   |
| `Device`          | `null`          | As above.                                                                                                                                                                                   |

## `Fusion` — Alternative Study 2

| Key                           | Default                                                                                 | Description                                                                                                                                                                                                  |
|-------------------------------|-----------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ZooFolder`                   | `null`                                                                                  | The finished model-zoo study folder feeding the fusion (e.g., `"Results/ViT-ModelZoo_20261202_101500"`). `null` discovers the newest `ViT-ModelZoo_<Timestamp>` folder under the results root automatically. |
| `Members`                     | `[]`                                                                                    | The member override; an empty list resolves automatically (the zoo's top-K, the configured order, then discovery of member folders with split predictions).                                                  |
| `Mechanisms`                  | `["SoftVoting", "HardVoting", "GeometricMean", "RankBorda", "Stacking", "SEAttention"]` | The fusion mechanisms evaluated by the study.                                                                                                                                                                |
| `WeightGridStep`              | `0.05`                                                                                  | The simplex grid step of the SoftVoting weight search (0.05 = 5% weight granularity; 0.0 disables and falls back to the uniform weighting).                                                                  |
| `Stacking.Solver`             | `"lbfgs"`                                                                               | The logistic-regression stacking solver (modern solvers only).                                                                                                                                               |
| `Stacking.MaxIter`            | `1000`                                                                                  | The stacking solver's maximum iteration count.                                                                                                                                                               |
| `Stacking.C`                  | `1.0`                                                                                   | The stacking regularization strength (inverse).                                                                                                                                                              |
| `SEAttention.HiddenReduction` | `4`                                                                                     | The bottleneck reduction of the SE-attention gate MLP.                                                                                                                                                       |
| `SEAttention.Epochs`          | `200`                                                                                   | The gate training epoch count.                                                                                                                                                                               |
| `SEAttention.LearningRate`    | `0.01`                                                                                  | The gate training learning rate.                                                                                                                                                                             |
| `SEAttention.WeightDecay`     | `0.0001`                                                                                | The gate training weight decay.                                                                                                                                                                              |
| `SEAttention.BatchSize`       | `256`                                                                                   | The gate training batch size.                                                                                                                                                                                |
| `SEAttention.Seed`            | `42`                                                                                    | The gate initialization seed.                                                                                                                                                                                |

## `ResourceMonitoring` — Alternative Studies 1 & 2

The sampler logs the CPU utilization (psutil), the GPU power draw (NVML when available), and the RAM usage;
integrates the energy in joules; and estimates the CO2 footprint from the configured carbon intensity.

| Key                       | Default                  | Description                                                                 |
|---------------------------|--------------------------|-----------------------------------------------------------------------------|
| `Enabled`                 | `true`                   | The global switch — `false` disables the monitor for both studies.          |
| `SamplingIntervalSeconds` | `1.0`                    | The sampling interval of the monitor.                                       |
| `CpuTdpWatts`             | `65.0`                   | The CPU thermal design power used for the CPU power estimate.               |
| `GpuTdpWatts`             | `300.0`                  | The GPU thermal design power used as the fallback when NVML is unavailable. |
| `Co2PerKwhKg`             | `0.4375`                 | The carbon intensity (kg CO2 per kWh) of the estimate.                      |
| `LogFileName`             | `"ResourceLog.csv"`      | The raw samples log file name.                                              |
| `ProfileFileName`         | `"ResourceProfile.json"` | The integrated profile file name.                                           |

## `StatisticalValidation` — Alternative Studies 1 & 2

| Key                        | Default | Description                                                                                                                                             |
|----------------------------|---------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `BootstrapSamples`         | `10000` | The bootstrap resample count for the accuracy intervals of the rankings and the split reports (the bootstrap seed defaults to the first `Seeds` entry). |
| `ConfidenceLevel`          | `0.95`  | The bootstrap coverage probability of every reported interval.                                                                                          |
| `PairwiseBootstrapSamples` | `1000`  | The light bootstrap count for the pairwise zoo/fusion McNemar comparisons.                                                                              |
| `CalibrationBins`          | `15`    | The number of confidence bins of the reliability diagrams and the ECE.                                                                                  |

## `Visualization` — Alternative Studies 1 & 2

| Key      | Default | Description                                                                              |
|----------|---------|------------------------------------------------------------------------------------------|
| `Dpi`    | `720`   | The figure resolution in dots per inch — matching the main pipeline's figure convention. |
| `Format` | `"png"` | The figure file extension: `"png"` or `"pdf"`.                                           |

## Verifying your configuration

```{tip} Run the pre-flight validator
`scripts/VerifyConfig.py` parses `config.pytorch.yaml` with the installed YAML reader, checks the essential
top-level keys, the experiment-grid types, and the path placeholders, and confirms the optional analysis
sections are well formed when present — the same checks CI runs on every push:

```bash
python scripts/VerifyConfig.py
```

```
