# Phase 3B — Explainable AI: Side-by-Side Visual Comparison

> Script: [
> `Phase3B_AdvancedXAIOnDataset.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase3B_AdvancedXAIOnDataset.py)
> · Configuration: shared analysis keys (`TargetSplit`, `MaxImagesPerClass`, `ImageSize`, `SpecificCheckpointPath`) ·
> Prerequisites: a finished Phase 1 run.

## What it does

Phase 3B generates a **single, combined side-by-side figure** for each image: the original image alongside the
XAI masks from all selected methods in a single grid row. The selected methods cover the full 18-technique CAM
suite of the HMB `CAMExplainerPyTorch` helper (the gradient-based, perturbation-based, activation-based, and
ViT-specific families — the same catalog as {doc}`Phase 3A <phase-03a>`).

The figures are exported in high-resolution `.png` and `.pdf`, ready for publication figures, presentation
slides, and detailed case studies.

## When to use it

Use this script when you need to **visually compare how different XAI methods highlight the exact same image** —
direct method-to-method comparison on identical inputs. It is highly recommended for generating high-quality
figures and case studies.

For method-organized batch processing of a whole split (raw masks per technique), use {doc}`Phase 3A
<phase-03a>` instead.

```{tip} XAI follow-up on persistent errors
The persistent errors surfaced by the {doc}`Phase 11 <phase-11>` misclassification-stability analysis are prime
XAI candidates — run Phase 3B after it to inspect what the model was looking at on the samples it always gets
wrong.
```

## How to run it

```bash
python Phase3B_AdvancedXAIOnDataset.py --config config.pytorch.yaml
```

The script automatically loads the model, samples images per class, and saves high-resolution `.png` and `.pdf`
figures containing the original image and all selected XAI overlays side-by-side.

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Model checkpoint     | `FinalModel.pt` of the reference run (or `SpecificCheckpointPath`)                 |
| Dataset              | The `DataDir` directories (class names resolved automatically)                     |

## Outputs

| Output                                            | Location                            |
|---------------------------------------------------|-------------------------------------|
| Side-by-side comparison figures (`.png` + `.pdf`) | `<Exp>/<Seed>/XAI_Results_Advanced` |

## Configuration

Every setting comes from `config.pytorch.yaml`: `DataDir`, `OutputDir`, `TargetSplit`, `MaxImagesPerClass`,
`ImageSize` (the effective input size), and `SpecificCheckpointPath`. The class names, the checkpoint, and the
selected methods are resolved automatically from the dataset folders and the experiment results — no variables
need to be edited inside the script. See the {doc}`Configuration Reference <configuration>` for the shared
analysis keys.
