# Phase 7 — Minority-Class Precision-Recall Curves

> Script: [
> `Phase7_MinorityClassPrecisionRecallCurves.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase7_MinorityClassPrecisionRecallCurves.py)
> · Configuration: shared analysis keys · Prerequisites: a finished Phase 1 run with exported detailed predictions.

## What it does

Phase 7 addresses **class imbalance** by evaluating the Area Under the Precision-Recall Curve (AUPRC) for
underrepresented classes — the metric ROC-AUC can be overly optimistic about:

- Parses the exported `DetailedPredictions.csv` of the reference experiment.
- Computes and visualizes the **per-class AUPRC**, highlighting the minority classes.
- Exports the precision-recall curves as both `.pdf` and `.png`.
- Prints the overall Weighted and Macro F1 scores (via
  `HMB.PerformanceMetrics.CalculatePerformanceMetrics`) so the imbalance story is quantitative, not anecdotal.

## When to run it

Whenever the dataset is imbalanced — the phase is the guard against models that achieve high accuracy by
simply ignoring rare classes.

```{tip} Follow it with threshold tuning
The operating-point question the curves leave open — how to actually lift a minority class's recall — is
answered by the {doc}`Phase 10 threshold optimization <phase-10>` analysis.
```

## How to run it

```bash
python Phase7_MinorityClassPrecisionRecallCurves.py
```

## Inputs

| Input                | Source                                                             |
|----------------------|--------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`                                     |
| Detailed predictions | The exported `DetailedPredictions.csv` tables of the reference run |

## Outputs

| Output                               | Location                    |
|--------------------------------------|-----------------------------|
| `PrecisionRecallCurves.pdf` / `.png` | `<Exp>/<Seed>/PRC_Analysis` |
| Weighted and Macro F1                | Printed to the console      |

## Configuration

The phase reads the shared analysis keys (`TargetSplit`, `StatMetric`) — no dedicated section exists for it.
See the {doc}`Configuration Reference <configuration>`.
