# The phase inventory

Every phase is a self-contained `Phase<N>_<Name>.py` script — one phase,
one script, no shared package. All of them read `config.pytorch.yaml`
through the single optional `--config` flag, and the numbered sequence
chains automatically: Phase 1 trains, Phase 2A/2B aggregate, Phases 3–17
analyze. The two `AltPhase` scripts stand outside the numbering as the
alternative model-zoo and fusion track.

**Every phase of the table below has its own dedicated documentation page** —
follow the link on the script name for the full walkthrough: what it does, when
to run it, its inputs, its outputs, and its configuration keys.

Run any phase from the repository root:

```bash
python Phase<N>_<Name>.py              # uses config.pytorch.yaml
python Phase<N>_<Name>.py --config <path>
```

## The main line

| Phase | Script                                                                          | What it does                                                                                                                                                                                                                          | Configuration section        |
|-------|---------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------|
| 1     | {doc}`Phase 1 <phase-01>` — `Phase1_PyTorchPretrainedViTPipeline.py`            | The training grid (model × optimizer × loss × seed) with checkpoints, curves, AMP/EMA/MixUp, and the per-split interpretation bundle.                                                                                                 | Top-level grid + `DataSplit` |
| 2A    | {doc}`Phase 2A <phase-02a>` — `Phase2A_CollectIndividualExperimentsResults.py`  | Collect the per-experiment metrics into split CSVs (`ValResults.csv`, `TestResults.csv`).                                                                                                                                             | —                            |
| 2B    | {doc}`Phase 2B <phase-02b>` — `Phase2B_CollectMultiTrialsExperimentsResults.py` | Aggregate the multi-seed runs into `RawResults.csv` with factor columns and mean ± standard deviation summaries.                                                                                                                      | —                            |
| 3A    | {doc}`Phase 3A <phase-03a>` — `Phase3A_PyTorchPretrainedViTXAI.py`              | XAI interpretations (Grad-CAM, RISE, Integrated Gradients) of the best run, organized by technique.                                                                                                                                   | `XAI` keys                   |
| 3B    | {doc}`Phase 3B <phase-03b>` — `Phase3B_AdvancedXAIOnDataset.py`                 | The advanced XAI pass over the dataset samples (the full 18-technique CAM suite, side-by-side).                                                                                                                                       | `XAI` keys                   |
| 4     | {doc}`Phase 4 <phase-04>` — `Phase4_ModelCalibrationAnalysis.py`                | Calibration analysis of the best run (ECE, reliability diagrams).                                                                                                                                                                     | —                            |
| 5     | {doc}`Phase 5 <phase-05>` — `Phase5_RobustnessPerturbationAnalysis.py`          | Perturbation robustness sweep of the best run, with optional seeded stratified subset sampling.                                                                                                                                       | `Robustness`                 |
| 6     | {doc}`Phase 6 <phase-06>` — `Phase6_RepresentationLearningEmbeddings.py`        | Latent embeddings with t-SNE/UMAP and clustering.                                                                                                                                                                                     | —                            |
| 7     | {doc}`Phase 7 <phase-07>` — `Phase7_MinorityClassPrecisionRecallCurves.py`      | Per-class precision-recall curves of the best run.                                                                                                                                                                                    | —                            |
| 8     | {doc}`Phase 8 <phase-08>` — `Phase8_CrossExperimentStatisticalAnalysis.py`      | Cross-experiment statistics with paired bootstrap tests.                                                                                                                                                                              | `CrossStat*` keys            |
| 9     | {doc}`Phase 9 <phase-09>` — `Phase9_InferenceEfficiencyProfiling.py`            | Efficiency profiling of every model (parameters, latency, GFLOPs, memory).                                                                                                                                                            | —                            |
| 10    | {doc}`Phase 10 <phase-10>` — `Phase10_ThresholdOptimizationAnalysis.py`         | Per-class decision-threshold tuning with coordinate-ascent search, bootstrap improvement intervals, and statistical plots.                                                                                                            | `ThresholdAnalysis`          |
| 11    | {doc}`Phase 11 <phase-11>` — `Phase11_MisclassificationStabilityAnalysis.py`    | Failure structure: error rates, confusion matrices, confidence behavior, cross-seed error stability.                                                                                                                                  | `ErrorStability`             |
| 12    | {doc}`Phase 12 <phase-12>` — `Phase12_AblationEffectDecomposition.py`           | Matched-pair factor decomposition of the experiment grid with bootstrapped confidence intervals.                                                                                                                                      | `AblationEffect`             |
| 13    | {doc}`Phase 13 <phase-13>` — `Phase13_UncertaintyDecompositionAnalysis.py`      | Deep-ensemble aleatoric/epistemic decomposition of the reference experiment.                                                                                                                                                          | `UncertaintyDecomposition`   |
| 14    | {doc}`Phase 14 <phase-14>` — `Phase14_DatasetCartographyLabelNoise.py`          | Cartography plane, learnability regions, and the label-noise audit.                                                                                                                                                                   | `DatasetCartography`         |
| 15    | {doc}`Phase 15 <phase-15>` — `Phase15_SelectivePredictionRiskCoverage.py`       | Risk-coverage curves, AURC/E-AURC, and coverage at target accuracy.                                                                                                                                                                   | `SelectivePrediction`        |
| 16    | {doc}`Phase 16 <phase-16>` — `Phase16_AccuracyEfficiencyParetoFront.py`         | Cross-model accuracy-vs-efficiency Pareto fronts with validated latency and recounted GFLOPs.                                                                                                                                         | `EfficiencyPareto`           |
| 17    | {doc}`Phase 17 <phase-17>` — `Phase17_OrdinalAgreementAnalysis.py`              | Ordinal agreement of every exported confusion matrix (quadratic/linear/identity weighted kappa, the error-distance profile, the per-class ordinal drift), with optional bootstrap intervals. Task-agnostic for any ordered class set. | `OrdinalAgreement`           |

## The alternative track

| Study | Script                                                                                   | What it does                                                                                                                                          | Configuration section            |
|-------|------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------|
| Alt 1 | {doc}`Alternative Study 1 <alt-phase-01>` — `AltPhase1_ModelZooIndividualExperiments.py` | The model-zoo study: every architecture as its own complete experiment, ranked with McNemar tests; produces the zoo folder the fusion study consumes. | `ModelZoo`, `ResourceMonitoring` |
| Alt 2 | {doc}`Alternative Study 2 <alt-phase-02>` — `AltPhase2_TopKFusionStudy.py`               | The top-K fusion study over the zoo's best members: soft/hard voting, geometric mean, rank-Borda, stacking, and SE-attention gating.                  | `Fusion`                         |

## The outputs

Every analysis phase writes under the experiment folder it analyzed (for example `<Exp>/<Seed>/Calibration`) or a
results-root folder for the
cross-experiment views (`AblationEffectAnalysis`, `AccuracyEfficiencyPareto`).
The complete artifact map — which phase reads what and writes where — is
the [Artifact Flow](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/ARCHITECTURE.md)
table in `ARCHITECTURE.md`, and the key output files are documented on the
{doc}`Results & Outputs <outputs>` page of this documentation.

```{note} One configuration source
A new behavior always lands behind a new YAML key with a sensible
default, inside the owning phase's section — so every section above can
be omitted entirely and the phase still runs with its defaults. That
contract is documented in CONTRIBUTING.md and enforced in review.
```
