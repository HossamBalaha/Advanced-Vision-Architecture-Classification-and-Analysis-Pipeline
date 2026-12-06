# Phase 9 — Inference Efficiency Profiling

> Script: [
> `Phase9_InferenceEfficiencyProfiling.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase9_InferenceEfficiencyProfiling.py)
> · Configuration: shared analysis keys · Prerequisites: a finished grid (the model list comes from `RawResults.csv`).

## What it does

Phase 9 quantifies the **computational cost of every model** in the grid — a mandatory metric for deployment
feasibility:

- Profiles each model with a dummy input through the modular `ProfileModelEfficiency` function from
  `HMB.Examples.ModelsInferenceEfficiencyProfiling`.
- Measures the **parameter count, inference latency, GFLOPs, throughput, peak memory, and the stacked memory
  breakdowns** (`HMB.PyTorchModelMemoryProfiler`).
- Renders the multi-metric **Pareto fronts** and the efficiency summary dashboards
  (`HMB.PlotsHelper.EfficiencyPlotter`).
- Exports the detailed CamelCase JSON profiles (e.g., `ModelNameDetailedProfile.json`).

## When to run it

After the grid — the profile table it produces is the direct input to the
{doc}`Phase 16 accuracy-efficiency Pareto analysis <phase-16>`, which continues from this phase's protocol.

## How to run it

```bash
python Phase9_InferenceEfficiencyProfiling.py
```

## Inputs

| Input      | Source                                                 |
|------------|--------------------------------------------------------|
| Model grid | The `ModelName` column of `RawResults.csv`             |
| Dataset    | The `DataDir` directories (for class-count resolution) |

## Outputs

| Output                                   | Location                                      |
|------------------------------------------|-----------------------------------------------|
| Per-model detailed profiles (JSON)       | `InferenceEfficiencyProfiling` (results root) |
| Efficiency dashboards and Pareto figures | `InferenceEfficiencyProfiling` (results root) |

## Configuration

The phase reads the shared analysis keys and the top-level grid — no dedicated section exists for it. See the
{doc}`Configuration Reference <configuration>`.

```{warning} Invalid micro-benchmarks
The HMB micro-benchmark can return an invalid (zero or non-finite) latency on some architectures (observed on
SwinTransformerV2). Phase 16 re-measures those cases locally with a synchronized warmup-plus-timed harness and
stamps the source in its `LatencySource` column.
```
