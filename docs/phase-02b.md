# Phase 2B — Collect Multi-Trial Experiment Results

> Script: [
> `Phase2B_CollectMultiTrialsExperimentsResults.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase2B_CollectMultiTrialsExperimentsResults.py)
> · Configuration: top-level path keys · Prerequisites: finished Phase 1 experiments (multiple seeds recommended).

## What it does

Phase 2B aggregates the multi-seed runs of every experiment into:

- `RawResults.csv` — the factor-encoded long table: `ExperimentName`, `RunName`, `SplitName`, `ModelName`,
  `OptimizerName`, `BatchSize`, `LossFunction`, and the metrics of every run. This is the table the analysis
  phases use to resolve the reference experiment and the model grid.
- `AggregatedResultsSummary.csv` — the mean ± standard deviation of every metric across the seed runs of each
  experiment, ready for rigorous reporting.

The experiment-name parsing into factor columns is what later powers the Phase 12 ablation decomposition (it
matches factor values by the parsed `ModelName`/`OptimizerName`/`BatchSize`/`LossFunction` columns).

## When to run it

After Phase 2A (which produces the split CSVs this phase consumes conceptually — both collectors walk the same
experiment folders). Always run it before the analysis phases: most of them resolve their inputs through
`RawResults.csv`.

## How to run it

```bash
# Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

## Inputs

| Input              | Source                                                           |
|--------------------|------------------------------------------------------------------|
| Experiment folders | `OutputDir`-rooted `Exp-*/Seed-*` directories written by Phase 1 |

## Outputs

| Output                         | Location     |
|--------------------------------|--------------|
| `RawResults.csv`               | Results root |
| `AggregatedResultsSummary.csv` | Results root |

## Configuration

Like Phase 2A, the phase reads the top-level path keys only — no additional knobs exist. See the
{doc}`Configuration Reference <configuration>` for the path keys.

```{tip} Statistical significance
Configure at least three seeds in `Seeds` (the default ships five) so the cross-experiment statistical analysis
(Phase 8) and the seed-ensemble phases (11, 13, 14, 15) have enough runs to work with.
```
