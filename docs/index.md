# Advanced Vision Architecture Classification and Analysis Pipeline

```{admonition} TL;DR
A production-grade PyTorch research pipeline for image classification with Vision
Transformers and other state-of-the-art architectures: one configuration file drives a
17-phase analysis suite — training grid, result aggregation, explainable AI, calibration,
robustness, uncertainty decomposition, dataset cartography, selective prediction, and
accuracy-efficiency Pareto analysis. Clone, install, point `config.pytorch.yaml` at your
dataset, and be training in five minutes — start with {doc}`Getting Started
<getting-started>`, then open the {doc}`Phase Inventory <phases>` for the map and the
**one dedicated page per phase** for the full walkthrough, the
{doc}`Configuration Reference <configuration>` for every key of `config.pytorch.yaml`,
and the {doc}`Results & Outputs <outputs>` page for the artifact map.
```

```{raw} html
<p style="display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.75rem 0 1.25rem;">
  <a href="https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline"><img alt="GitHub repo" src="https://img.shields.io/badge/GitHub-HossamBalaha%2FAdvanced--Vision--Architecture-181717?logo=github"></a>
  <a href="https://hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/"><img alt="Project site" src="https://img.shields.io/badge/project_site-GitHub_Pages-0f6cbd?logo=github"></a>
  <a href="https://advanced-vision-classification-and-analysis-pipeline.readthedocs.io/"><img alt="Docs on ReadTheDocs" src="https://img.shields.io/badge/docs-ReadTheDocs-8ca1af?logo=readthedocs"></a>
  <a href="https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/LICENSE"><img alt="License: Academic and Non-Commercial" src="https://img.shields.io/badge/License-Academic%20%26%20Non--Commercial-orange"></a>
  <a href="https://www.python.org/"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/CONTRIBUTING.md"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen?logo=github"></a>
  <a href="https://www.buymeacoffee.com/hossammbalaha"><img alt="Buy Me A Coffee" src="https://img.shields.io/badge/Buy_Me_A_Coffee-say_thanks-FFDD00?logo=buy-me-a-coffee&logoColor=black"></a>
</p>
```

> One configuration file, twenty-one standalone phase scripts, and a complete
> multi-phase evaluation framework for rigorous image-classification research.

The pipeline covers a configurable training grid over ViTs, CNNs, KANs, hybrid, and
quantum-inspired architectures (30+ model options through `timm`), advanced optimizers,
histopathology-grade augmentations, integrated Explainable AI (Grad-CAM, RISE, Integrated
Gradients), and a rigorous analysis suite: model calibration, robustness perturbations,
representation learning, cross-experiment statistics, threshold optimization,
misclassification stability, ablation decomposition, uncertainty decomposition, dataset
cartography, selective prediction, ordinal agreement, and accuracy-efficiency Pareto
analysis — plus the alternative model-zoo and Top-K fusion studies.

This documentation is the guided entry to the repository: the exhaustive reference stays
in the repository itself — [
`README.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/README.md)
for the complete feature inventory and quick-start,
[
`ARCHITECTURE.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/ARCHITECTURE.md)
for the phase inventory and artifact flow, and
[
`Commands.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Commands.md)
for the step-by-step execution guide.

## The documentation map

|    | Section                                            | What you will find                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|----|----------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 🚀 | **{doc}`Getting Started <getting-started>`**       | Install the stack, organize a dataset, run Phase 1, aggregate the results — and verify your configuration with `scripts/VerifyConfig.py` before the first run.                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 🧭 | **{doc}`The Phase Inventory <phases>`**            | The one-table map of all 21 scripts — each row links to the **dedicated page of that phase** elaborating what it does, when to run it, its inputs, outputs, and configuration section.                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ⚙️ | **{doc}`Configuration Reference <configuration>`** | Every key of `config.pytorch.yaml` on a single page — the training grid, the hyperparameters, and every optional analysis section, each key with its default and its effect.                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 📈 | **{doc}`Results & Outputs <outputs>`**             | The reference benchmark results, the hierarchical output structure, the key output files, and the example console run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 📚 | **{doc}`Learning Resources <resources>`**          | The curated video library behind every technique the pipeline uses — ViTs, XAI, calibration, robustness, embeddings, statistics, histopathology, and topological losses.                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 📖 | **The repository references**                      | The [README](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/README.md) (features, configuration guide, experimental results), [ARCHITECTURE.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/ARCHITECTURE.md) (design principles, artifact flow), and [Commands.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Commands.md) (the full command walk-through).                                               |
| 🛠️ | **Developer Guide**                                | How to contribute: [CONTRIBUTING.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/CONTRIBUTING.md) (the one-phase-one-script contract), [SECURITY.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/SECURITY.md) (the reporting policy).                                                                                                                                                                                                                                     |
| 📜 | **Project pages**                                  | The [known-issues tracker](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/UPDATES.md), the [disclaimer](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/DISCLAIMER.md), the [IP notice](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/IP_NOTICE.md), and the [attribution record](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/ATTRIBUTION.md). |

## Quick facts

| Area                                                                                 | Count   |
|--------------------------------------------------------------------------------------|---------|
| Standalone phase scripts (Phases 1–17 with sub-phases, plus two alternative studies) | **21**  |
| Supported architectures (standard, exotic, and hybrid ViT families)                  | **30+** |
| Integrated XAI techniques (CAM family, RISE, Integrated Gradients)                   | **18**  |
| Fusion mechanisms in the Top-K study                                                 | **6**   |
| Configuration-driven phases (all through one `config.pytorch.yaml`)                  | **All** |

## License & attribution

The pipeline is released under an **Academic and Non-Commercial** license by
[Hossam Magdy Balaha](https://hossambalaha.github.io/). See the repository's
[
`LICENSE`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/LICENSE),
[
`DISCLAIMER.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/DISCLAIMER.md),
and [
`CITATION.cff`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/CITATION.cff)
for terms, limitations, and citation. The
[
`IP_NOTICE.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/IP_NOTICE.md)
states what the license gives and what it reserves.

Cite the pipeline via the machine-readable `CITATION.cff` (GitHub's "Cite this
repository" dialog renders it), or with the BibTeX entry:

```bibtex
@software{Balaha_Advanced_Vision_Architecture_Pipeline,
  author = {Balaha, Hossam Magdy},
  title = {Advanced Vision Architecture Classification and Analysis Pipeline},
  year = {2026},
  url = {https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline}
}
```

Support is optional and always appreciated:
[Buy Me A Coffee ☕](https://www.buymeacoffee.com/hossammbalaha) — the coffee QR ships
on the [project site](https://hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/)
and the badge rides in the repository README.

```{toctree}
:caption: Start Here
:maxdepth: 2

getting-started.md
phases.md
configuration.md
outputs.md
resources.md
```

```{toctree}
:caption: The Main Line
:maxdepth: 2

phase-01.md
phase-02a.md
phase-02b.md
phase-03a.md
phase-03b.md
phase-04.md
phase-05.md
phase-06.md
phase-07.md
phase-08.md
phase-09.md
phase-10.md
phase-11.md
phase-12.md
phase-13.md
phase-14.md
phase-15.md
phase-16.md
phase-17.md
```

```{toctree}
:caption: The Alternative Track
:maxdepth: 2

alt-phase-01.md
alt-phase-02.md
```
