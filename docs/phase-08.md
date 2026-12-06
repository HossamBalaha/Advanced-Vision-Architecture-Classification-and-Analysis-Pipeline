# Phase 8 — Cross-Experiment Statistical Analysis

> Script: [
> `Phase8_CrossExperimentStatisticalAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase8_CrossExperimentStatisticalAnalysis.py)
> · Configuration: the shared `CrossStat*` keys · Prerequisites: multiple seed folders of a finished experiment.

## What it does

Phase 8 provides **mathematical proof that performance differences across random seeds are statistically
significant** rather than due to chance:

- Aggregates the configured metric (e.g., `WeightedAccuracy`) from the `TestEvaluationMetrics.json` files across
  all seed directories of the reference experiment.
- Bootstraps the test set (`CrossStatBootstrap`, `CrossStatBootstrapSamples`, `CrossStatBootstrapSeed`) to
  generate a per-seed metric distribution.
- Runs the pairwise statistical tests with **Cohen's *d* effect sizes** (console-printed).
- Renders the high-quality **Raincloud, Box, and Violin plots** (via
  `HMB.StatisticalAnalysisHelper.PlotMetrics`) of the cross-seed metric distributions.

## When to run it

After the multi-seed grid — this is the reproducibility evidence a rigorous report needs before claiming a
performance number.

## How to run it

```bash
python Phase8_CrossExperimentStatisticalAnalysis.py
```

## Inputs

| Input                | Source                                                     |
|----------------------|------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`                             |
| Per-seed metrics     | The `TestEvaluationMetrics.json` files of the seed folders |
| Detailed predictions | For the paired bootstrap resampling                        |

## Outputs

| Output                                                                  | Location                    |
|-------------------------------------------------------------------------|-----------------------------|
| `<Metric>_Raincloud.pdf`, `<Metric>_Boxplot.pdf`, `<Metric>_Violin.pdf` | `<Exp>/StatisticalAnalysis` |
| Pairwise t-test results + Cohen's *d*                                   | Printed to the console      |

## Configuration

The statistical knobs are the shared `CrossStat*` keys:

| Key                         | Default | Description                                                           |
|-----------------------------|---------|-----------------------------------------------------------------------|
| `CrossStatBootstrap`        | `true`  | Bootstrap the test set to generate a per-seed metric distribution     |
| `CrossStatBootstrapSamples` | `1000`  | The number of bootstrap resamples drawn per seed                      |
| `CrossStatBootstrapSeed`    | `42`    | The seed controlling the resampling (shared across seeds for pairing) |
| `CrossStatAlpha`            | `0.05`  | The significance level of the confidence intervals and tests          |
| `CrossStatPredictionFile`   | `null`  | An optional explicit prediction filename (null = auto-detect)         |

See the {doc}`Configuration Reference <configuration>` for the full entry.
