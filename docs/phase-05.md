# Phase 5 — Robustness & Perturbation Analysis

> Script: [
> `Phase5_RobustnessPerturbationAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase5_RobustnessPerturbationAnalysis.py)
> · Configuration: the optional `Robustness` section · Prerequisites: a finished Phase 1 run (checkpoint + dataset).

## What it does

Phase 5 quantifies the model's **resilience against real-world imaging degradations** by executing controlled
corruptions on the test subset and measuring the accuracy and calibration decay across severity levels:

- The perturbation families: Gaussian noise, brightness shifts, JPEG compression, speckle noise, and contrast
  variations (configurable through `Robustness.Perturbations`).
- The severity sweep: every family is evaluated at the configured `Robustness.SeverityLevels`.
- The reported metrics: **Mean Corruption Error (mCE)**, high-resolution accuracy heatmaps across severity
  levels, and Expected Calibration Error (ECE) heatmaps under perturbation (saved as both `.png` and `.pdf`).

The evaluation goes through `HMB.PyTorchHelper.EvaluateModelOnPerturbations` — a robust prediction callable that
seamlessly handles diverse input formats (Tensor, NumPy, PIL).

## When to run it

Before trusting a model in any safety-critical or clinical setting. A model that collapses under mild noise is
not deployment-ready regardless of its clean accuracy.

## How to run it

```bash
python Phase5_RobustnessPerturbationAnalysis.py
```

## Inputs

| Input                | Source                               |
|----------------------|--------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`       |
| Model checkpoint     | `FinalModel.pt` of the reference run |
| Dataset              | The `DataDir` split directories      |

## Outputs

| Output                                                 | Location                  |
|--------------------------------------------------------|---------------------------|
| `RobustnessReport.json` (mCE + provenance echo)        | `<Exp>/<Seed>/Robustness` |
| `AccuracyHeatmap.png`, `EceHeatmap.png` (+ `.pdf`)     | `<Exp>/<Seed>/Robustness` |
| `RobustnessResults.json` (returned results dictionary) | `<Exp>/<Seed>/Robustness` |

## Configuration

The evaluation grid is fully configuration-driven through the optional `Robustness` section:

| Key              | Default                                                     | Description                                                                                                                                                                        |
|------------------|-------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Perturbations`  | `["gaussian", "brightness", "jpeg", "speckle", "contrast"]` | The perturbation families evaluated                                                                                                                                                |
| `SeverityLevels` | `[0.1, 0.2, 0.3, 0.4, 0.5]`                                 | The severity levels evaluated per family                                                                                                                                           |
| `MaxSamples`     | `200`                                                       | The maximum number of samples evaluated per family                                                                                                                                 |
| `Subset`         | `"test"`                                                    | The data split evaluated                                                                                                                                                           |
| `SamplingMode`   | `"enumerated"`                                              | `"enumerated"` keeps the first `MaxSamples` files per class in enumeration order; `"stratified"` stages a class-balanced, seeded random subset with a persisted selection manifest |
| `SamplingSeed`   | `42`                                                        | The seed of the stratified draw                                                                                                                                                    |
| `Dpi`            | `720`                                                       | The figure resolution                                                                                                                                                              |

Every key defaults to the exact previous behavior, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>` for the full entry.
