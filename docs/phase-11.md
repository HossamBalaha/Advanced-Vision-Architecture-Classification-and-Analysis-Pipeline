# Phase 11 — Misclassification Stability Analysis

> Script: [
> `Phase11_MisclassificationStabilityAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase11_MisclassificationStabilityAnalysis.py)
> · Configuration: the optional `ErrorStability` section · Prerequisites: the exported test detailed predictions of the
> reference experiment's seed runs.

## What it does

Phase 11 characterizes the **failure structure** of the trained model — an auditable error report answering
three questions:

1. **Where does it err?** The per-class error rates with their cross-seed mean and standard deviation, the mean
   confusion matrix, and the top confused class pairs.
2. **How confident is it when it errs?** The confidence distributions of the correct versus the misclassified
   samples, the overconfident-error rate above `ErrorStability.ConfidenceThreshold`, and the confidence
   separation AUC.
3. **How stable are the failures across the seed runs?** The per-sample error counts over the aligned test sets
   (persistent errors, fluctuating samples, and the stable-correct majority), plus the error-stability curve.

The stability section is computed whenever the seed runs share the identical aligned test set (the
folder-based dataset layout); otherwise the per-seed analyses remain valid and the stability section is skipped
with a message.

```{tip} Persistent errors are XAI candidates
The persistent errors are the prime candidates for a follow-up {doc}`Phase 3B <phase-03b>` XAI run — inspect
what the model attends to on the samples it gets wrong under every seed.
```

## When to run it

After the multi-seed grid, before writing the limitations section of the paper — this phase *is* that section's
evidence.

## How to run it

```bash
python Phase11_MisclassificationStabilityAnalysis.py
```

## Inputs

| Input                | Source                                                                                             |
|----------------------|----------------------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`                                                                     |
| Detailed predictions | The `TestDetailedPredictions.csv` tables of every seed run, aligned by the exported sample indexes |

## Outputs

| Output                                                                                             | Location                       |
|----------------------------------------------------------------------------------------------------|--------------------------------|
| `PerClassErrorRates.csv`                                                                           | `<Exp>/ErrorStabilityAnalysis` |
| `ConfidenceAnalysis.csv`                                                                           | `<Exp>/ErrorStabilityAnalysis` |
| `TopConfusedPairs.csv`                                                                             | `<Exp>/ErrorStabilityAnalysis` |
| `SampleStability.csv` (per-sample error counts, dominant class, status)                            | `<Exp>/ErrorStabilityAnalysis` |
| `ErrorStabilitySummary.json`                                                                       | `<Exp>/ErrorStabilityAnalysis` |
| Per-class error-rate bars, confidence distributions, mean confusion heatmap, error-stability curve | `<Exp>/ErrorStabilityAnalysis` |

## Configuration

| Key                   | Default | Description                                                                              |
|-----------------------|---------|------------------------------------------------------------------------------------------|
| `ConfidenceThreshold` | `0.9`   | The confidence level above which a misclassified sample counts as an overconfident error |
| `TopConfusedPairs`    | `10`    | The number of top confused class pairs reported from the mean confusion matrix           |
| `Dpi`                 | `720`   | The figure resolution                                                                    |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
