# Phase 15 — Selective Prediction & Risk-Coverage Analysis

> Script: [
> `Phase15_SelectivePredictionRiskCoverage.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase15_SelectivePredictionRiskCoverage.py)
> · Configuration: the optional `SelectivePrediction` section · Prerequisites: the seed runs of the reference
> experiment.

## What it does

Phase 15 answers the safety-critical question every medical-imaging reviewer asks: **how much accuracy
improves with abstention?**

- Every sample of every seed run is **ranked by the model confidence**, and the coverage of the
  most-confident predictions sweeps from 0 to 1.
- The phase resolves the **risk-coverage curves** with the cross-seed mean, the **AURC** (the area under the
  risk-coverage curve) and **E-AURC** (the excess area against the optimal ordering) of every seed run.
- It resolves the **minimal coverage reaching every configured target accuracy**
  (`SelectivePrediction.TargetAccuracies`).
- It reports the **per-class retention at the strictest target** — which classes stay covered and which are
  abandoned when the model abstains.

## When to run it

Whenever a wrong prediction costs more than a deferred one — triage, screening, and any human-in-the-loop
deployment.

## How to run it

```bash
python Phase15_SelectivePredictionRiskCoverage.py
```

## Inputs

| Input                | Source                                 |
|----------------------|----------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`         |
| Detailed predictions | The per-seed test detailed predictions |

## Outputs

| Output                                         | Location                    |
|------------------------------------------------|-----------------------------|
| Risk-coverage curves (cross-seed mean)         | `<Exp>/SelectivePrediction` |
| AURC / E-AURC per seed run                     | `<Exp>/SelectivePrediction` |
| Coverage-at-target table + per-class retention | `<Exp>/SelectivePrediction` |

## Configuration

| Key                | Default              | Description                                              |
|--------------------|----------------------|----------------------------------------------------------|
| `TargetAccuracies` | `[0.99, 0.95, 0.90]` | The target accuracies whose minimal coverage is resolved |
| `Dpi`              | `720`                | The figure resolution                                    |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
