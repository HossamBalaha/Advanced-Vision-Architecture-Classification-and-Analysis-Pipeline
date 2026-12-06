# Alternative Study 2 — Top-K Fusion Study

> Script: [
> `AltPhase2_TopKFusionStudy.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/AltPhase2_TopKFusionStudy.py)
> · Configuration: the `Fusion` section · Prerequisites: a finished model-zoo study ({doc}`Alt Phase 1 <alt-phase-01>`).

## What it does

The fusion layer consumes the top-K members resolved by the model-zoo ranking (or an explicit
`Fusion.Members` override) and fuses their **per-sample prediction probabilities at the probability level** with
six mechanisms, each fit on the members' validation probabilities and evaluated on the held-out test
probabilities:

| Mechanism       | Description                                                                                                                                                   |
|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `SoftVoting`    | Weighted arithmetic mean; simplex weights grid-searched on validation Macro-F1 (`Fusion.WeightGridStep`).                                                     |
| `HardVoting`    | Majority vote over member predictions with summed-probability tie-breaks.                                                                                     |
| `GeometricMean` | Mean of log-probabilities (consensus sharpening, calibration-robust).                                                                                         |
| `RankBorda`     | Borda count over per-member class rankings (ordinal only).                                                                                                    |
| `Stacking`      | Multinomial logistic-regression meta-learner over concatenated probabilities.                                                                                 |
| `SEAttention`   | Learned **Squeeze-and-Excitation attention** gate: a bottleneck MLP with sigmoid outputs re-scales every member-class probability channel before aggregation. |

The study **never re-trains any backbone**: it reads the persisted per-sample probabilities, so it runs in
seconds on a CPU-only host. Member alignment is verified by filename and label columns before any mechanism is
fit, so the fusion is provably applied to the same samples in the same order for every member.

Every mechanism gets its own bundle under the fusion study folder (fit curve, learned parameters, weight and
gate figures, `FusionState.p`, resource profile, per-split evaluation artifact sets, and per-sample predictions
with both the member and the fused probability columns), plus the aggregated comparison, the ranking, the
member agreement matrix, and the McNemar significance tests against the best individual member. The report
explicitly records whether the best mechanism beats the best individual member (`BestMechanismBeatsBestMember` in
`FusionReport.json`) for the contribution claim.

## When to run it

After the model-zoo study — the fusion quantifies whether an ensemble of the top architectures is worth more
than the best single one.

## How to run it

```bash
# Fuse the zoo's automatic top-K selection; the zoo folder is resolved from
# Fusion.ZooFolder (null = the newest ViT-ModelZoo_<Timestamp> study folder).
python AltPhase2_TopKFusionStudy.py

# Member and mechanism overrides live in the Fusion section of config.pytorch.yaml
# (ZooFolder, Members, Mechanisms, and the per-mechanism hyperparameters).
```

## Inputs

| Input                | Source                                                                                       |
|----------------------|----------------------------------------------------------------------------------------------|
| Zoo study folder     | `Fusion.ZooFolder`, or the newest `ViT-ModelZoo_<Timestamp>` folder discovered automatically |
| Member probabilities | The per-split `Predictions.csv` tables of the zoo members                                    |

## Outputs

```text
Results/ViT-ModelZoo-Fusion_<Timestamp>/
 ├── Train/<Mechanism>/               (fit curve, FusionState.p, learned parameters,
 │                                     weight and SE-gate figures, resource profile)
 ├── Val/<Mechanism>/                 (the unified interpretation bundle + member probabilities)
 ├── Test/<Mechanism>/                (the unified interpretation bundle; TestMemberProbabilities.csv
 │                                     carries both the member and the fused columns)
 ├── Aggregated/
 │   ├── FusionComparison.csv/.png   (members versus mechanisms comparison)
 │   ├── FusionReport.json            (incl. BestMechanismBeatsBestMember)
 │   ├── FusionStatisticalTests.json  (McNemar + paired bootstrap vs the best member)
 │   ├── MemberAgreementMatrix.png
 │   └── ResourceProfileComparison.png
 ├── execution.log
 └── metadata.json
```

## Configuration

The `Fusion` section carries `ZooFolder`, `Members`, `Mechanisms`, `WeightGridStep`, and the per-mechanism
hyperparameters (`Stacking` and `SEAttention` blocks). See the {doc}`Configuration Reference <configuration>`
for every entry.
