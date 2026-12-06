# Phase 1 — The Training Grid

> Script: [
> `Phase1_PyTorchPretrainedViTPipeline.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase1_PyTorchPretrainedViTPipeline.py)
> · Configuration: top-level training keys of `config.pytorch.yaml` · Prerequisites: a prepared dataset and a valid
> configuration.

## What it does

Phase 1 is the heart of the pipeline: the configurable **training grid**. The script iterates through every
combination of `ModelName` × `Optimizer` × `LossFunction` × `Seeds`, training each combination as a separate,
fully documented experiment. A single run of this script can therefore produce many experiments, each with its own
output folder, checkpoint, curves, and evaluation artifacts.

Every experiment applies the configured advanced-training machinery:

- **Automatic Mixed Precision (AMP)** for faster training and lower memory usage.
- **Exponential Moving Average (EMA)** of the model weights for better generalization.
- **MixUp / CutMix** soft-target augmentation (when enabled).
- **Gradient accumulation** for simulating larger batch sizes on limited GPU memory.
- **Gradient clipping**, periodic checkpoints, early stopping by the `JudgeBy` criterion, and optional
  resumption from the last checkpoint.
- The **histopathology-specific preprocessing** options (stain jitter, background removal, color deconvolution)
  when enabled for medical imaging datasets.

After training, the phase evaluates the best checkpoint on the validation and test splits and exports the complete
per-split **interpretation bundle**: the HMB confusion matrix (visual and CSV), ROC curves with AUC, the
classification report, the CamelCase metrics JSON, and the detailed per-sample predictions (`DetailedPredictions.csv`).

## When to run it

Always first — every other phase consumes the artifacts this one produces. Run it once per grid; the numbered
analysis phases then work on the exported results.

## How to run it

```bash
# Execute the main pipeline with the default configuration file.
python Phase1_PyTorchPretrainedViTPipeline.py

# Or point at an explicit configuration file.
python Phase1_PyTorchPretrainedViTPipeline.py --config YourConfig.yaml
```

## Inputs

| Input         | Source                                                                              |
|---------------|-------------------------------------------------------------------------------------|
| Dataset       | The `DataDir` directory (class folders, or a pre-split `train`/`val`/`test` layout) |
| Configuration | `config.pytorch.yaml` — the training grid and hyperparameters                       |

## Outputs

Each experiment writes to `OutputDir`-rooted folders:

```text
Results/Exp-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>/
 ├── BestModel.pt               # The best checkpoint (by JudgeBy)
 ├── TrainingHistory.png/.csv   # Loss and accuracy curves
 ├── ClassHistograms.png        # Class distribution across splits
 ├── ConfigUsed.yaml            # Exact configuration echo
 ├── Train/                     # Training metrics and plots
 ├── Val/                       # Validation interpretation bundle
 └── Test/                      # Test interpretation bundle
    ├── TestClassificationReport.txt
    ├── TestCM.png / TestCM.csv
    ├── TestDetailedPredictions.csv
    └── TestEvaluationMetrics.json
```

The per-split `DetailedPredictions.csv` tables are the fuel for most later analysis phases (threshold tuning,
error stability, uncertainty decomposition, cartography, risk-coverage).

## Configuration

The phase is driven by the top-level training keys — the grid (`ModelName`, `Optimizer`, `LossFunction`, `Seeds`), the
hyperparameters (`LearningRate`, `Scheduler`, `ImageSize`, `BatchSize`, `NumEpochs`, `Patience`), the advanced-training
switches (`UseAmp`, `AccumulationSteps`, `UseEma`, `UseMixup`, `MixupAlpha`, `CutmixAlpha`, `LabelSmoothing`), the
control
keys (`JudgeBy`, `SaveEvery`, `MaxGradNorm`, `ResumeFromCheckpoint`), the preprocessing keys (`UseAugmentation`,
`UseStainJitter`, `UseBackgroundRemoval`, `UseColorDeconvolution`), and the split keys (`Device`, `DataSplit`). See the
{doc}`Configuration Reference <configuration>` for every key, its default, and
its effect.

```{note} Supported architectures
The `ModelName` list accepts 30+ architectures — the standard ViT family (StandardViT, T2TViT, HierarchicalViT,
CLIPViT, Swin V1/V2, DeiT, ConvNeXt V1/V2, MaxViT, BEiT, FastViT, EVA02, EfficientNetV2Large, and the large
high-resolution variants), the hybrid classical-quantum `QuantumResNet`, and the experimental families (KAN,
Neural ODE, Spiking, Hypernetwork, LiquidSSM, TestTimeEvolving, TensorNetworkEntangled, DiffusionPriorEnergy,
FractalResonance, TopologicalQuantum, HolographicInterference, NeuromorphicLiquidState ViTs).
```

```{tip} Pretrained weights for custom architectures
Set `UsePretrainedCustomModels: true` with a `PretrainedModelName` (a `timm` ViT) to initialize the patch
embedding, class token, positional encoding, normalization, and classification head of a custom from-scratch
architecture with ImageNet weights — a significant boost on small datasets.
```
