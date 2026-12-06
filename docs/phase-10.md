# Phase 10 — Threshold Optimization Analysis

> Script: [
> `Phase10_ThresholdOptimizationAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase10_ThresholdOptimizationAnalysis.py)
> · Configuration: the optional `ThresholdAnalysis` section · Prerequisites: the exported Val/Test detailed predictions
> of the reference experiment.

## What it does

Phase 10 is a **post-hoc per-class decision-threshold analysis**: it turns the exported prediction probabilities
into an actionable per-class operating point. One probability scale per class is tuned on the tuning split
(`ThresholdAnalysis.TuningSplit`, the validation split by default) through a **coordinate-ascent search** over
the candidate grid (`ThresholdAnalysis.ScaleGrid`), maximizing the configured `StatMetric`; the tuned scales
are then applied to the target split (`TargetSplit`) and compared against the plain argmax baseline.

The semantics of the scales: values below 1.0 **suppress** a class and values above 1.0 **boost** it —
typically lifting the recall of minority classes at a small precision cost, exactly the operating-point question
left open by the {doc}`Phase 7 precision-recall curves <phase-07>`.

Every seed run reports the baseline-versus-tuned objective on both splits, the paired bootstrap distribution of
the test improvement with its confidence interval, and the per-class precision/recall/F1 deltas; the phase
closes with the aggregated cross-seed summary, the per-class scale profiles, and the statistical plots of the
improvement distributions.

## When to run it

After the grid, when the class imbalance (or a specific clinical cost matrix) makes the argmax rule the wrong
operating point.

## How to run it

```bash
python Phase10_ThresholdOptimizationAnalysis.py
```

## Inputs

| Input                | Source                                                                                        |
|----------------------|-----------------------------------------------------------------------------------------------|
| Reference experiment | Resolved through `RawResults.csv` and the `StatMetric` key                                    |
| Detailed predictions | The exported `ValDetailedPredictions.csv` and `TestDetailedPredictions.csv` of every seed run |

## Outputs

| Output                                                                | Location                  |
|-----------------------------------------------------------------------|---------------------------|
| `ThresholdComparison.csv` (per-seed baseline vs tuned + bootstrap CI) | `<Exp>/ThresholdAnalysis` |
| `ClasswiseMetrics.csv` (per-class precision/recall/F1 deltas)         | `<Exp>/ThresholdAnalysis` |
| `ThresholdScales.csv` (the tuned per-class scales)                    | `<Exp>/ThresholdAnalysis` |
| `ThresholdAnalysisSummary.json`                                       | `<Exp>/ThresholdAnalysis` |
| `ClassScaleHeatmap.png`, `MetricComparisonBars.png`                   | `<Exp>/ThresholdAnalysis` |

## Configuration

| Key                      | Default                            | Description                                                              |
|--------------------------|------------------------------------|--------------------------------------------------------------------------|
| `TuningSplit`            | `"val"`                            | The split whose detailed predictions tune the per-class scales           |
| `ScaleGrid`              | `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0]` | The candidate scale grid searched per class (1.0 = the argmax baseline)  |
| `CoordinateAscentPasses` | `2`                                | The number of full coordinate-ascent sweeps (stops early when converged) |
| `BootstrapSamples`       | `1000`                             | The number of paired bootstrap resamples of the test improvement         |
| `BootstrapSeed`          | `42`                               | The seed controlling the bootstrap resampling                            |
| `Dpi`                    | `720`                              | The figure resolution                                                    |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
