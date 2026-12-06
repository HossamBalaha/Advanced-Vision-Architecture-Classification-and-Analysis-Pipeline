# Phase 2A — Collect Individual Experiment Results

> Script: [
> `Phase2A_CollectIndividualExperimentsResults.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase2A_CollectIndividualExperimentsResults.py)
> · Configuration: top-level path keys · Prerequisites: at least one finished Phase 1 experiment.

## What it does

Phase 2A walks the experiment folders produced by the training grid and collects the per-experiment metrics into
two consolidated CSV tables at the results root:

- `ValResults.csv` — the validation-split metrics of every experiment.
- `TestResults.csv` — the test-split metrics of every experiment.

Each row carries the experiment's directory-identifying fields (model, optimizer, batch size, loss function, seed)
alongside its metrics, so the tables are directly analyzable in any spreadsheet or statistical tool.

## When to run it

After the main pipeline (and after any additional seeds are appended). It is the first half of the aggregation
pair — run it before Phase 2B, which builds the factor-encoded long table the analysis phases resolve.

## How to run it

```bash
# Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py
```

## Inputs

| Input              | Source                                                           |
|--------------------|------------------------------------------------------------------|
| Experiment folders | `OutputDir`-rooted `Exp-*/Seed-*` directories written by Phase 1 |

## Outputs

| Output            | Location     |
|-------------------|--------------|
| `ValResults.csv`  | Results root |
| `TestResults.csv` | Results root |

## Configuration

The phase reads the same top-level `DataDir`/`OutputDir` keys as the training grid to locate the experiment
folders; it carries no additional knobs. See the {doc}`Configuration Reference <configuration>` for the path keys.

```{note} Idempotent collection
Re-running the collector simply rewrites the CSVs from the folders on disk, so it is safe to run it any number
of times as seeds are added.
```
