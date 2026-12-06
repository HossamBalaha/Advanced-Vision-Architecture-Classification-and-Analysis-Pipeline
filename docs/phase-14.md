# Phase 14 — Dataset Cartography & Label-Noise Audit

> Script: [
> `Phase14_DatasetCartographyLabelNoise.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase14_DatasetCartographyLabelNoise.py)
> · Configuration: the optional `DatasetCartography` section · Prerequisites: the seed runs of the reference experiment.

## What it does

Phase 14 is a **dataset-quality audit**: it maps every sample of the reference experiment onto the **dataset-cartography
plane**:

- The X axis is the **mean confidence** across the seed runs.
- The Y axis is the **confidence spread** across the seed runs.
- The plane is partitioned into the learnability regions by the configured boundaries
  (`DatasetCartography.HighConfidence`, `LowConfidence`, and `StdThreshold`): **easy-to-learn, hard-to-learn,
  ambiguous, and borderline**.

On top of the plane, the **label-noise audit** exports the samples the ensemble consistently (`MinAgreement`) and
confidently (`HighConfidence`) predicts as another class than the annotated label — the
`LabelNoiseCandidates.csv` table of **suspected label errors for manual review**.

The phase closes with the cartography plane figure, the per-class region distribution, and the
correctness-versus-confidence profile.

## When to run it

Before blaming the model — a cartography pass frequently reveals that the "hard" samples are mislabeled, not
misunderstood.

## How to run it

```bash
python Phase14_DatasetCartographyLabelNoise.py
```

## Inputs

| Input                | Source                                 |
|----------------------|----------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`         |
| Detailed predictions | The per-seed test detailed predictions |

## Outputs

| Output                                                                  | Location                   |
|-------------------------------------------------------------------------|----------------------------|
| Cartography plane + per-class region distribution + correctness profile | `<Exp>/DatasetCartography` |
| `LabelNoiseCandidates.csv` (the manual-review shortlist)                | `<Exp>/DatasetCartography` |

## Configuration

| Key              | Default | Description                                                                              |
|------------------|---------|------------------------------------------------------------------------------------------|
| `HighConfidence` | `0.9`   | The mean-confidence boundary of the easy-to-learn region                                 |
| `LowConfidence`  | `0.5`   | The mean-confidence boundary of the hard-to-learn region                                 |
| `StdThreshold`   | `0.1`   | The confidence-spread boundary separating the ambiguous region                           |
| `MinAgreement`   | `0.8`   | The minimum fraction of seed runs agreeing on the wrong class of a label-noise candidate |
| `TopCandidates`  | `25`    | The number of label-noise candidates exported for manual review                          |
| `ConfidenceBins` | `10`    | The number of confidence bins of the correctness profile                                 |
| `Dpi`            | `720`   | The figure resolution                                                                    |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
