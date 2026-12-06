# Phase 4 — Model Calibration Analysis

> Script: [
> `Phase4_ModelCalibrationAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase4_ModelCalibrationAnalysis.py)
> · Configuration: shared analysis keys · Prerequisites: a finished Phase 1 run with exported detailed predictions.

## What it does

Phase 4 evaluates whether the model's **confidence aligns with its actual accuracy** — a critical requirement
for safe deployment (clinical and otherwise). The analysis:

- Computes the **Expected Calibration Error (ECE)** by binning the predicted probabilities and measuring the
  gap between confidence and observed per-bin accuracy.
- Renders a high-quality **reliability diagram** (`ReliabilityDiagram.pdf`) visualizing the calibration curve,
  exposing overconfidence or underconfidence at a glance.

The evaluation runs on the test split of the reference experiment through
`HMB.PerformanceMetrics.ComputeECEPlotReliability`.

## When to run it

After the training grid — a model with strong accuracy but poor calibration is risky in deployment; this phase
quantifies exactly that. Pair it with the {doc}`uncertainty decomposition <phase-13>` for the full uncertainty
picture.

## How to run it

```bash
python Phase4_ModelCalibrationAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Detailed predictions | The exported `TestDetailedPredictions.csv` of the reference run                    |

## Outputs

| Output                   | Location                   |
|--------------------------|----------------------------|
| `ReliabilityDiagram.pdf` | `<Exp>/<Seed>/Calibration` |
| ECE metric               | Printed to the console     |

## Configuration

The phase reads the shared analysis keys (`TargetSplit`, `StatMetric`, `SpecificCheckpointPath`) — no dedicated
section exists for it. See the {doc}`Configuration Reference <configuration>`.
