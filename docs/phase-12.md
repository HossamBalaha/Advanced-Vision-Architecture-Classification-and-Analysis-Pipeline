# Phase 12 — Ablation Effect Decomposition

> Script: [
> `Phase12_AblationEffectDecomposition.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase12_AblationEffectDecomposition.py)
> · Configuration: the optional `AblationEffect` section · Prerequisites: the `RawResults.csv` of a finished
> multi-factor grid.

## What it does

Phase 12 isolates the **marginal effect of every experiment-grid factor** exactly as a top-tier ablation study
requires:

- The records of `RawResults.csv` are grouped into **matched contexts** in which every factor except the studied
  one is identical (`AblationEffect.Factors` defaults to the `ModelName`, `OptimizerName`, `BatchSize`, and
  `LossFunction` columns Phase 2B builds from the experiment names).
- The seed runs of two factor values inside the same context are **paired by their run names**, and the
  per-seed deltas of the configured `StatMetric` are **bootstrapped** into the confidence interval of the mean
  marginal effect.
- Comparisons sharing at least `AblationEffect.MinSeedsForCI` seed runs are **flagged significant** when their
  interval excludes zero; comparisons sharing fewer seed runs (for example a grid cell executed with a single
  seed) keep their mean delta but are reported without a confidence interval and are never flagged significant —
  the `AblationComparisons.csv` table discloses the estimability in its `CIEstimable` column.
- One **forest plot per factor** renders the effect sizes (the non-estimable comparisons in gray), and the
  pooled means of every factor value close the phase.

This is the table a reviewer asks for first.

## When to run it

After a grid that actually varies multiple factors — the decomposition needs the matched contexts to pair
against.

## How to run it

```bash
python Phase12_AblationEffectDecomposition.py
```

## Inputs

| Input       | Source                                                  |
|-------------|---------------------------------------------------------|
| Factor grid | `RawResults.csv` (the factor columns built by Phase 2B) |

## Outputs

| Output                                                                    | Location                                |
|---------------------------------------------------------------------------|-----------------------------------------|
| `AblationComparisons.csv` (effect sizes, CIs, significance, estimability) | `AblationEffectAnalysis` (results root) |
| Per-factor forest plots                                                   | `AblationEffectAnalysis` (results root) |
| Pooled factor-value means                                                 | `AblationEffectAnalysis` (results root) |

## Configuration

| Key                | Default                                                       | Description                                                                                   |
|--------------------|---------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| `Factors`          | `["ModelName", "OptimizerName", "BatchSize", "LossFunction"]` | The experiment-grid factors studied by the decomposition                                      |
| `MinSeedsForCI`    | `2`                                                           | The minimum number of shared seed runs a comparison needs for a bootstrap confidence interval |
| `BootstrapSamples` | `1000`                                                        | The number of bootstrap resamples of the mean paired deltas                                   |
| `BootstrapSeed`    | `42`                                                          | The seed controlling the bootstrap resampling                                                 |
| `Dpi`              | `720`                                                         | The figure resolution                                                                         |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
