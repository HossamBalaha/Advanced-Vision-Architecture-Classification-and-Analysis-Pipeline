# Phase 13 — Uncertainty Decomposition Analysis

> Script: [
> `Phase13_UncertaintyDecompositionAnalysis.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase13_UncertaintyDecompositionAnalysis.py)
> · Configuration: the optional `UncertaintyDecomposition` section · Prerequisites: the seed runs of the reference
> experiment over the identical aligned test set.

## What it does

Phase 13 treats the seed runs of the reference experiment as a **deep ensemble** over the identical aligned
test set and splits the total predictive uncertainty of every sample into its two components:

- The **aleatoric component** — the mean entropy of the seed distributions: the *irreducible data noise*.
- The **epistemic component** — the mutual information between the members and the label: the *reducible model
  uncertainty*.

The phase exports:

- The per-sample decomposition table.
- The per-class profiles with the real class names.
- The **separation AUC** of the epistemic component against the ensemble errors (does model uncertainty
  actually predict mistakes?).
- The **most epistemically uncertain samples** (the labeling/modeling follow-up shortlist).
- The uncertainty landscape figures: the aleatoric-versus-epistemic scatter, the per-class bars, and the pooled
  histograms.

## When to run it

After the multi-seed grid — it is the uncertainty half of the deployment story (the
{doc}`calibration analysis <phase-04>` is the other half).

## How to run it

```bash
python Phase13_UncertaintyDecompositionAnalysis.py
```

## Inputs

| Input                | Source                                                                         |
|----------------------|--------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`                                                 |
| Detailed predictions | The per-seed test detailed predictions, aligned by the exported sample indexes |

## Outputs

| Output                                               | Location                         |
|------------------------------------------------------|----------------------------------|
| Per-sample decomposition + per-class profiles        | `<Exp>/UncertaintyDecomposition` |
| Top epistemically uncertain samples + separation AUC | `<Exp>/UncertaintyDecomposition` |
| Uncertainty landscape figures                        | `<Exp>/UncertaintyDecomposition` |

## Configuration

| Key                   | Default | Description                                                                |
|-----------------------|---------|----------------------------------------------------------------------------|
| `TopUncertainSamples` | `20`    | The number of most epistemically uncertain samples exported in the summary |
| `Dpi`                 | `720`   | The figure resolution                                                      |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.
