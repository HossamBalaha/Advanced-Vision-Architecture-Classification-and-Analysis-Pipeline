# Phase 17 — Ordinal Agreement Analysis

> Script: [
> `Phase17_OrdinalAgreementAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase17_OrdinalAgreementAnalysis.py)
> · Configuration: the optional `OrdinalAgreement` section · Prerequisites: the exported confusion matrices of the
> experiment grid.

## What it does

Phase 17 measures **ordinal agreement** for any dataset whose classes carry a meaningful order (grading
scales, severity stages, maturity levels):

- It reads **every exported confusion matrix** of the experiment grid (the `<Split>CM.csv` files of the run
  directories) and computes the **quadratic weighted kappa**, the **linear weighted kappa**, and the **unweighted Cohen
  kappa** per run, then aggregates them per experiment across the runs.
- It reports the **ordinal error-distance profile**: the share of misclassifications at each ordinal distance
  and the mean absolute error distance.
- It reports the **per-class ordinal drift**: the net upward/downward leakage shares of every class.
- Optional **percentile bootstrap confidence intervals** are available on every kappa (multinomial resampling of
  the confusion-matrix cells through the `BootstrapSamples`/`BootstrapSeed`/`BootstrapConfidence` keys).

The phase is fully **task-agnostic**: the class order is inferred from the confusion-matrix headers or supplied
explicitly through `OrdinalAgreement.ClassNames`, and degenerate matrices are reported as *not estimable*
instead of raising.

## When to run it

Whenever the class set is ordinal — plain accuracy treats a two-stage error the same as a six-stage error;
the kappa family does not.

## How to run it

```bash
# Run the ordinal agreement analysis over every exported confusion matrix.
python Phase17_OrdinalAgreementAnalysis.py
```

## Inputs

| Input              | Source                                                                                                 |
|--------------------|--------------------------------------------------------------------------------------------------------|
| Confusion matrices | The exported `<Split>CM.csv` files of the run directories (`OrdinalAgreement.Split` selects the split) |

## Outputs

| Output                              | Location                                  |
|-------------------------------------|-------------------------------------------|
| `OrdinalAgreementRecords.json`      | `OrdinalAgreementAnalysis` (results root) |
| `OrdinalAgreementSummary.json`      | `OrdinalAgreementAnalysis` (results root) |
| `OrdinalAgreementPerRun.csv`        | `OrdinalAgreementAnalysis` (results root) |
| `OrdinalAgreementPerExperiment.csv` | `OrdinalAgreementAnalysis` (results root) |

## Configuration

| Key                   | Default  | Description                                                                                    |
|-----------------------|----------|------------------------------------------------------------------------------------------------|
| `Split`               | `"test"` | The split whose exported confusion matrices are analyzed                                       |
| `ClassNames`          | `null`   | An explicit ordered class list; null infers the order from the confusion-matrix column headers |
| `BootstrapSamples`    | `1000`   | The bootstrap resample count for the kappa confidence intervals (0 disables)                   |
| `BootstrapSeed`       | `42`     | The seed shared by the bootstrap resampling                                                    |
| `BootstrapConfidence` | `0.95`   | The bootstrap coverage probability of the reported intervals                                   |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
