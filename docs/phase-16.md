# Phase 16 — Accuracy-Efficiency Pareto Front Analysis

> Script: [
> `Phase16_AccuracyEfficiencyParetoFront.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase16_AccuracyEfficiencyParetoFront.py)
> · Configuration: the optional `EfficiencyPareto` section · Prerequisites: a finished grid (Phase 9 protocol continues
> here).

## What it does

Phase 16 continues from the {doc}`Phase 9 inference-efficiency profiling <phase-09>` into the full **cross-model
trade-off analysis**:

- Every model of the grid is resolved from `RawResults.csv` and profiled with the same HMB efficiency protocol.
- **Every returned latency is validated**: an invalid zero or non-finite HMB micro-benchmark result (observed on
  `SwinTransformerV2`) is re-measured locally with a synchronized warmup-plus-timed harness and stamped with its
  source in the `LatencySource` column.
- The inference cost is **recounted with the attention-aware PyTorch flop counter**
  (`EfficiencyPareto.RecountGFLOPs`, multiply-accumulate convention — restoring the literature-comparable
  GFLOPs of the transformer architectures the layer-level profiler undercounts; the raw HMB value stays in
  `HmbTotalGFLOPs`).
- The validated measurements are merged with the **cross-seed accuracy distribution** of every model (the mean
  and standard deviation of the `StatMetric` across the seed runs).
- The merged table powers the **Pareto fronts of the accuracy against every configured efficiency dimension**
  (`EfficiencyPareto.Dimensions`: the latency, GFLOPs, parameters, and peak memory by default), the **efficiency-ratio
  rankings** (the accuracy per ms, per GFLOP, per million parameters, and per memory MB),
  and the trade-off figures with the Pareto members highlighted and the cross-seed accuracy error bars.

## When to run it

After the grid, when the deployment question is "which model gives the most accuracy per millisecond" rather
than "which model is most accurate".

## How to run it

```bash
python Phase16_AccuracyEfficiencyParetoFront.py
```

## Inputs

| Input               | Source                                              |
|---------------------|-----------------------------------------------------|
| Model grid          | The `ModelName` column of `RawResults.csv`          |
| Cross-seed accuracy | The seed runs of every model in `RawResults.csv`    |
| Dataset             | The `DataDir` directories (for the profiling input) |

## Outputs

| Output                                                                           | Location                                  |
|----------------------------------------------------------------------------------|-------------------------------------------|
| Validated efficiency table (`LatencySource`, `HmbTotalGFLOPs`, recounted GFLOPs) | `AccuracyEfficiencyPareto` (results root) |
| Pareto fronts per efficiency dimension                                           | `AccuracyEfficiencyPareto` (results root) |
| Efficiency-ratio rankings + trade-off figures                                    | `AccuracyEfficiencyPareto` (results root) |

## Configuration

| Key                        | Default                                                                 | Description                                                                |
|----------------------------|-------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `Dimensions`               | `["AverageLatencyMs", "TotalGFLOPs", "ParameterCount", "PeakMemoryMb"]` | The efficiency dimensions of the Pareto fronts                             |
| `LatencyWarmupIterations`  | `10`                                                                    | The warmup forward passes of the local latency re-measurement              |
| `LatencyMeasureIterations` | `100`                                                                   | The timed forward passes of the local latency re-measurement               |
| `RecountGFLOPs`            | `true`                                                                  | Recount the inference GFLOPs with the attention-aware PyTorch flop counter |
| `Dpi`                      | `720`                                                                   | The figure resolution                                                      |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
