# Phase 3A — Explainable AI: Batch Processing by Method

> Script: [
> `Phase3A_PyTorchPretrainedViTXAI.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase3A_PyTorchPretrainedViTXAI.py)
> · Configuration: shared analysis keys (`TargetSplit`, `MaxImagesPerClass`, `SpecificCheckpointPath`) · Prerequisites:
> a finished Phase 1 run.

## What it does

Phase 3A generates **Class Activation Mapping (CAM) visualizations** for the trained model across a specified
dataset split, using the `CAMExplainerPyTorch` helper of the
[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package). The script iterates through multiple
attribution methods and saves the resulting heatmaps **organized by technique** (separate outputs for Grad-CAM,
SmoothGrad, etc.), including the raw masks and the per-method individual visualizations.

The supported attribution families:

- **Gradient-based:** Grad-CAM, Grad-CAM++, XGrad-CAM, Layer-CAM, SmoothGrad-CAM++, Grad × Input.
- **Perturbation-based:** Occlusion, Ablation-CAM.
- **Activation-based:** Score-CAM, Eigen-CAM.
- **Other:** Saliency, SmoothGrad, Integrated Gradients, RISE, Feature Ablation, ViT Grad-CAM, ViT XGrad-CAM,
  ViT Eigen-CAM.

## When to use it

Use this script when you need to process an **entire dataset split efficiently** and want the XAI outputs
organized by technique. It is ideal for large-scale dataset analysis or when you need to extract raw masks and
individual visualizations separated by method.

For a **side-by-side visual comparison** of every method on the same image, use {doc}`Phase 3B <phase-03b>`
instead.

## How to run it

```bash
python Phase3A_PyTorchPretrainedViTXAI.py --config config.pytorch.yaml
```

The script automatically loads the model (the best checkpoint of the reference experiment), samples up to
`MaxImagesPerClass` images per class from the specified split, and generates the CAM overlays for all supported
methods.

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Model checkpoint     | `FinalModel.pt` of the reference run (or `SpecificCheckpointPath`)                 |
| Dataset              | The `DataDir` directories (class names are resolved automatically)                 |

## Outputs

| Output                            | Location                   |
|-----------------------------------|----------------------------|
| Per-method CAM heatmaps and masks | `<Exp>/<Seed>/XAI_Results` |

## Configuration

Every setting comes from `config.pytorch.yaml` — the same file as the main pipeline: `DataDir` (the dataset
root), `OutputDir` (locates the experiment folders), `TargetSplit` (the analyzed split: `train`, `val`, or
`test`), `MaxImagesPerClass` (the per-class sample limit), and `SpecificCheckpointPath` (an explicit checkpoint,
null = the best from training). See the {doc}`Configuration Reference <configuration>` for the shared analysis
keys.
