# Results & Output Artifacts

## Experimental results (reference benchmark)

To demonstrate the robustness and generalization capabilities of the pipeline, the model was evaluated on the
[Garbage Classification Dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification/data)
available on Kaggle. This dataset comprises 6 distinct classes: cardboard, glass, metal, paper, plastic, and
trash.

The model was tested on a held-out test set of 257 images. The pipeline achieved an overall **Accuracy of
93.39%** and a **Macro F1-Score of 0.92**, indicating strong performance across all categories.

### Classification report

```text
              precision    recall  f1-score   support

   cardboard       1.00      0.88      0.94        41
       glass       0.94      0.98      0.96        51
       metal       0.95      1.00      0.98        41
       paper       0.92      0.95      0.93        60
     plastic       0.98      0.86      0.91        49
       trash       0.70      0.93      0.80        15

    accuracy                           0.93       257
   macro avg       0.92      0.93      0.92       257
weighted avg       0.94      0.93      0.93       257
```

### Confusion matrix

| Actual \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|--------------------|-----------|-------|-------|-------|---------|-------|
| **cardboard**      | 36        | 0     | 0     | 5     | 0       | 0     |
| **glass**          | 0         | 50    | 1     | 0     | 0       | 0     |
| **metal**          | 0         | 0     | 41    | 0     | 0       | 0     |
| **paper**          | 0         | 0     | 0     | 57    | 1       | 2     |
| **plastic**        | 0         | 2     | 1     | 0     | 42      | 4     |
| **trash**          | 0         | 1     | 0     | 0     | 0       | 14    |

### Analytical observations

- **Metal** and **Glass** exhibited near-perfect recall and precision, demonstrating robust feature extraction
  for rigid, reflective materials.
- **Cardboard** and **Plastic** showed high precision but slightly lower recall, suggesting that a minority of
  instances were misclassified as paper or trash due to visual similarities.
- **Trash** achieved the lowest precision (0.70), which is expected given its high visual variance and inherent
  overlap with other categories, though it maintained a high recall (0.93).

## Output structure

Upon completion, results are organized hierarchically; when the advanced analysis scripts are executed,
additional directories are populated:

```text
Results/
 ├── Exp-EVA02-AdamW-16-CrossEntropy/
 │   ├── Seed-42/
 │   │   ├── Train/                    # Training metrics and plots
 │   │   ├── Val/                      # Validation metrics and plots
 │   │   ├── Test/
 │   │   │   ├── TestClassificationReport.txt
 │   │   │   ├── TestCM.png
 │   │   │   ├── TestDetailedPredictions.csv
 │   │   │   └── TestEvaluationMetrics.json
 │   │   ├── Calibration/
 │   │   │   └── ReliabilityDiagram.pdf
 │   │   ├── Robustness/
 │   │   │   ├── RobustnessReport.json
 │   │   │   ├── AccuracyHeatmap.png
 │   │   │   └── EceHeatmap.png
 │   │   ├── Embeddings/
 │   │   │   ├── Embeddings.pkl
 │   │   │   ├── Embeddings_Metadata.csv
 │   │   │   ├── tSNE_Analysis/        # t-SNE plots and cluster metrics
 │   │   │   └── UMAP_Analysis/        # UMAP plots and cluster metrics
 │   │   ├── PRC_Analysis/
 │   │   │   └── PrecisionRecallCurves.pdf / .png
 │   │   ├── EfficiencyProfiling/
 │   │   │   └── EVA02DetailedProfile.json, EfficiencyDashboard.png
 │   │   ├── ThresholdAnalysis/        # Phase 10: aggregated across all seeds
 │   │   ├── ErrorStabilityAnalysis/   # Phase 11: aggregated across all seeds
 │   │   ├── BestModel.pt              # The best model weights
 │   │   ├── ClassHistograms.png       # Class distribution across splits
 │   │   ├── ConfigUsed.yaml           # Exact configuration used
 │   │   └── TrainingHistory.png       # Loss and accuracy curves
 │   └── StatisticalAnalysis/          # Aggregated across all seeds
 │       ├── WeightedAccuracy_Raincloud.pdf
 │       ├── WeightedAccuracy_Boxplot.pdf
 │       └── WeightedAccuracy_Violin.pdf
 ├── ValResults.csv
 ├── TestResults.csv
 ├── AggregatedResultsSummary.csv
 └── RawResults.csv
```

The model-zoo and fusion studies write their own `ViT-ModelZoo_<Timestamp>` and
`ViT-ModelZoo-Fusion_<Timestamp>` folders — see the {doc}`Alternative Study 1 <alt-phase-01>` and
{doc}`Alternative Study 2 <alt-phase-02>` pages for their layouts.

## Key output files

| File                                                        | Meaning                                                                                                                                                                                                                   |
|-------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `BestModel.pt`                                              | The trained model state dictionary, ready for deployment.                                                                                                                                                                 |
| `DetailedPredictions.csv`                                   | Per-image predictions, actual labels, and prediction probabilities for granular error analysis.                                                                                                                           |
| `EvaluationMetrics.json`                                    | A structured JSON with all calculated mathematical metrics.                                                                                                                                                               |
| `TrainingHistory.png`                                       | Visual plots of the training and validation loss/accuracy over epochs.                                                                                                                                                    |
| `AggregatedResultsSummary.csv`                              | The mean ± standard deviation metrics across all random seeds.                                                                                                                                                            |
| `Predictions.csv`                                           | The per-sample prediction-probability table (Filename, True, Pred, Prob0..ProbK-1) exported with the unified interpretation bundle for every zoo model and every fusion mechanism — it is also the fusion input contract. |
| `ResourceProfile.json` / `ResourceLog.csv`                  | The execution timing, power, energy, CO2 estimate, and per-phase timings of every individual model experiment and every fusion mechanism.                                                                                 |
| `ModelZooRanking.csv` / `TopModels.json`                    | The probability-derived ranking of all architectures and the resolved top-K selection feeding the fusion study.                                                                                                           |
| `ThresholdComparison.csv` / `ThresholdAnalysisSummary.json` | The per-seed and aggregated baseline-versus-tuned threshold comparison of the Phase 10 analysis.                                                                                                                          |
| `SampleStability.csv` / `ErrorStabilitySummary.json`        | The per-sample cross-seed stability table and the aggregated failure statistics of the Phase 11 analysis.                                                                                                                 |
| `FusionReport.json` / `FusionStatisticalTests.json`         | The complete fusion comparison, the McNemar significance tests against the best member, and the explicit `BestMechanismBeatsBestMember` contribution flag.                                                                |

## Example console output

```text
Starting Advanced Vision Architecture Classification and Analysis Pipeline
Using device: cuda
Data Directory: ...
Output Directory: ...
Preparing data loaders...
Found 6 classes: ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
Train samples: 2054
Val samples: 257
Test samples: 257
Data loaders ready.
Class histograms saved to ./Results/ClassHistograms.png
============================================================
Starting Experiment: Exp-Swin-Prodigy-64-Focal | Seed: 42
Output Directory: ./Results/Exp-Swin-Prodigy-64-Focal/Seed-42
============================================================
Epoch 1/500 - Train Loss: 0.9114 - Train Acc: 0.5971 - Val Loss: 0.8052 - Val Acc: 0.6119
  Saved new best model with validation loss = 0.8052
Epoch 2/500 - Train Loss: 0.7142 - Train Acc: 0.6850 - Val Loss: 0.5765 - Val Acc: 0.7761
  Saved new best model with validation loss = 0.5765
...
Epoch 12/500 - Train Loss: 0.8921 - Train Acc: 0.7812 - Val Loss: 0.9102 - Val Acc: 0.7150
  Early stopping triggered after 12 epochs. Best Val Loss: 0.3027
Training history plots saved to ./Results/TrainingHistory.png
Starting evaluation: savePlots=True | outputDir=./Results/Exp-Swin-Prodigy-64-Focal/Seed-42 | prefix=Test
Confusion matrix saved to ./Results/Exp-Swin-Prodigy-64-Focal/Seed-42/Test/TestCM.png
Pipeline Complete | Results saved to ./Results/Exp-Swin-Prodigy-64-Focal/Seed-42
============================================================
All experiments completed.
```
