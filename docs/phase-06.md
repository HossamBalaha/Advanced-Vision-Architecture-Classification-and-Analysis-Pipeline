# Phase 6 — Representation Learning & Latent Space Analysis

> Script: [
> `Phase6_RepresentationLearningEmbeddings.py`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Phase6_RepresentationLearningEmbeddings.py)
> · Configuration: shared analysis keys · Prerequisites: a finished Phase 1 run (checkpoint + dataset).

## What it does

Phase 6 proves that the model learns **meaningful, linearly separable class clusters in the latent space**,
providing deep insight into the feature representation and the model's decision boundaries:

- Extracts the **penultimate-layer embeddings** (automatically handling both ViT CLS tokens and CNN spatial
  averaging).
- Projects them with **t-SNE and UMAP** (through `HMB.ExplainabilityHelper.TSNEFeaturesExplainability` and
  `UMAPFeaturesExplainability`).
- Scores the cluster quality with the **Silhouette, Davies-Bouldin, and Calinski-Harabasz** indices.
- Highlights the misclassified samples inside the projections and annotates the class centroids.
- Exports both interactive Plotly HTML files and static high-quality figures.

## When to run it

After training, to validate that the learned representation actually separates the classes — the t-SNE/UMAP
view is often the first figure a reviewer asks for in a representation-learning discussion.

## How to run it

```bash
python Phase6_RepresentationLearningEmbeddings.py
```

## Inputs

| Input                | Source                               |
|----------------------|--------------------------------------|
| Reference experiment | Resolved from `RawResults.csv`       |
| Model checkpoint     | `FinalModel.pt` of the reference run |
| Dataset              | The `DataDir` split directories      |

## Outputs

| Output                                                                 | Location                  |
|------------------------------------------------------------------------|---------------------------|
| `Embeddings.pkl` (raw feature vectors)                                 | `<Exp>/<Seed>/Embeddings` |
| `Embeddings_Metadata.csv` (true labels, predictions, filenames)        | `<Exp>/<Seed>/Embeddings` |
| `tSNE_Analysis/` (interactive HTML + static figures + cluster metrics) | `<Exp>/<Seed>/Embeddings` |
| `UMAP_Analysis/` (interactive HTML + static figures + cluster metrics) | `<Exp>/<Seed>/Embeddings` |

## Configuration

The phase reads the shared analysis keys (`TargetSplit`, `StatMetric`, `SpecificCheckpointPath`, and the
`Visualization`-style figure settings) — no dedicated section exists for it. See the
{doc}`Configuration Reference <configuration>`.
