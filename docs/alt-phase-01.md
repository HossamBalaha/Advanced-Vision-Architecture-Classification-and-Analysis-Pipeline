# Alternative Study 1 — Model-Zoo Individual Experiments

> Script: [
> `AltPhase1_ModelZooIndividualExperiments.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/AltPhase1_ModelZooIndividualExperiments.py)
> · Configuration: the `ModelZoo`, `Project`, `ResourceMonitoring`, `StatisticalValidation`, and `Visualization`
> sections · Prerequisites: the dataset and the shared training configuration.

## What it does

The model-zoo layer answers the question **"which architecture family is the best on my dataset?"** with a
fair, leakage-free protocol: every configured architecture runs as its **own complete individual experiment**
through the same main pipeline and the **identical shared training protocol** — same data split, same optimizer,
same loss function, same seed, same hyperparameters, all inherited from the existing configuration keys.

No model plays the baseline of another model: the zoo treats every architecture as an equal independent
candidate. Each model then owns its full artifact bundle — checkpoint, training curves, the complete
per-split interpretation set of the main pipeline plus the probability-level extras (per-class probabilities,
the fusion input contract, reliability diagrams, precision-recall curves, score distributions, misclassified
samples, and the bootstrap ranking metrics), its own `ExecutionLog.log`, and its own resource profile.

Finally, the zoo layer:

- **Ranks the models** by the configured probability-derived metric (`ModelZoo.SelectionMetric`: `TestMacroF1`,
  `TestAccuracy`, or `TestRocAuc`).
- **Resolves the top-K members** (`ModelZoo.TopK`) for the fusion study.
- Runs the **pairwise McNemar significance tests** between all models.

## When to run it

Before the fusion study — it produces the zoo folder `AltPhase2` consumes. It stands *outside* the numbered
analysis sequence as an alternative track.

## How to run it

```bash
# Full zoo study over the existing ModelName list with the shared seed.
python AltPhase1_ModelZooIndividualExperiments.py

# Optional shared-protocol overrides live in the ModelZoo section of config.pytorch.yaml
# (Models, Seed, SelectionMetric, TopK, OptimizerName, LossFunction, NumEpochs, BatchSize,
#  ImageSize, LearningRate, Patience, Scheduler, Device);
# every null/empty key inherits the existing top-level configuration above.
```

## Inputs

| Input             | Source                                                                                            |
|-------------------|---------------------------------------------------------------------------------------------------|
| Architecture list | The `ModelName` key (or the `ModelZoo.Models` override)                                           |
| Shared protocol   | The existing top-level training keys (first `Optimizer`/`LossFunction` entries, `NumEpochs`, ...) |
| Dataset           | The `DataDir` directories                                                                         |

## Outputs

The study folder layout:

```text
Results/ViT-ModelZoo_<Timestamp>/
 ├── <Model>/                       (one complete individual experiment per model)
 │   ├── FinalModel.pt              (the trained checkpoint)
 │   ├── TrainingHistory.pdf/.csv
 │   ├── ConfigUsed.yaml
 │   ├── ZooRunReport.json          (probability-derived metrics + resource profile)
 │   ├── ResourceProfile.json       (timing, power, energy, CO2, phase timings)
 │   ├── ResourceLog.csv
 │   ├── ExecutionLog.log
 │   ├── Val/  Test/                (the SAME interpretation bundle as the main pipeline
 │   │                                plus the probability extras — Predictions.csv is the
 │   │                                fusion input contract)
 │   └── Train/
 ├── Aggregated/
 │   ├── ModelZooRanking.csv/.png   (ranked metrics + parameters + time + energy + bootstrap CIs)
 │   ├── TopModels.json             (the resolved top-K selection for the fusion study)
 │   ├── ModelZooComparisons.json   (pairwise McNemar tests between all models)
 │   ├── ModelZooReport.json / ModelZooStatistics.json
 │   ├── ModelComparisonMatrix.png / ResourceProfileComparison.png
 ├── execution.log
 └── metadata.json
```

## Configuration

The `ModelZoo` section only *overrides* the inherited protocol; every key left null or empty inherits the
existing top-level values. See the {doc}`Configuration Reference <configuration>` for the full
`ModelZoo`, `Project`, `ResourceMonitoring`, `StatisticalValidation`, and `Visualization` entries.
