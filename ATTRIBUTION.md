# Attribution

This file credits the author of this repository, the third-party components it depends on, and the resources
it builds upon. It complements the `LICENSE` file (the Academic and Non-Commercial policy of this project) and
the `CITATION.cff` file (the machine-readable citation metadata).

## Author

This repository is designed and maintained by **Hossam Magdy Balaha**.

- **Role:** Ph.D. Candidate and Graduate Teaching Assistant, Bioengineering Department, J.B. Speed School of
  Engineering, University of Louisville, USA; and Assistant Lecturer, Computer Engineering and Control Systems
  Department, Faculty of Engineering, Mansoura University, Egypt.
- **Research areas:** Medical Image Analysis, Deep Learning, Machine Learning, Computer Vision, Digital Image
  Processing, Soft Computing, and Meta-heuristic Optimization.
- **Online CV (contact and full profiles):** [h[https://hossambalaha.github.io/](https://hossambalaha.github.io/)
- **GitHub:** [h[https://github.com/HossamBalaha](https://github.com/HossamBalaha)
- **Contact:** h3ossam@gmail.com

Author details on this page were verified against the author's official online CV in December 2026.

## Citing This Work

If you use this pipeline, or any part of it, in your research, please cite it using the metadata in the
[CITATION.cff](CITATION.cff) file. The preferred citation follows the author's citation guidance published on
the online CV.

## Third-Party Libraries

This pipeline is built on top of open-source libraries. Each library remains the property of its respective
authors and is governed by its own upstream license. The main dependencies (matching the install instructions
in the [README](README.md) and `requirements.txt`) are:

| Library                                                                                                                                           | Used For                                                                                         | Upstream                                                                                                     |
|---------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| [PyTorch](https://pytorch.org/), `torchvision`, `torchaudio`                                                                                      | Deep learning framework, models, training, and inference (BSD-3-Clause)                          | [h[https://github.com/pytorch/pytorch](https://github.com/pytorch/pytorch)                                   |
| [timm](https://github.com/huggingface/pytorch-image-models)                                                                                       | Pretrained Vision Transformer and modern architecture implementations (Apache-2.0)               | [h[https://github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) |
| [OpenAI CLIP](https://github.com/openai/CLIP)                                                                                                     | CLIP-based vision model support (MIT)                                                            | [h[https://github.com/openai/CLIP](https://github.com/openai/CLIP)                                           |
| [PennyLane](https://pennylane.ai/)                                                                                                                | Quantum machine learning and hybrid classical-quantum models (Apache-2.0)                        | [h[https://github.com/PennyLaneAI/pennylane](https://github.com/PennyLaneAI/pennylane)                       |
| [HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package)                                                                        | Plotting, statistical analysis, efficiency profiling, and model-zoo helpers (by the same author) | [h[https://github.com/HossamBalaha/HMB-Helpers-Package](https://github.com/HossamBalaha/HMB-Helpers-Package) |
| [Sphinx](https://www.sphinx-doc.org/) + [Furo](https://github.com/pradyunsg/furo) + [MyST Parser](https://github.com/executablebooks/MyST-Parser) | The documentation toolchain that renders docs/ on ReadTheDocs (BSD-2-Clause / MIT / MIT)         | [https://github.com/sphinx-doc/sphinx](https://github.com/sphinx-doc/sphinx)                                 |
| [lion-pytorch](https://github.com/lucidrains/lion-pytorch)                                                                                        | The Lion optimizer (MIT)                                                                         | [https://github.com/lucidrains/lion-pytorch](https://github.com/lucidrains/lion-pytorch)                     |
| [prodigyopt](https://github.com/boundaryml/prodigy)                                                                                               | The Prodigy optimizer                                                                            | [https://github.com/boundaryml/prodigy](https://github.com/boundaryml/prodigy)                               |
| [schedulefree](https://github.com/facebookresearch/schedule_free)                                                                                 | Schedule-Free optimizers                                                                         | [https://github.com/facebookresearch/schedule_free](https://github.com/facebookresearch/schedule_free)       |
| [NumPy](https://numpy.org/)                                                                                                                       | Numerical computing (BSD-3-Clause)                                                               | [https://github.com/numpy/numpy](https://github.com/numpy/numpy)                                             |
| [scikit-learn](https://scikit-learn.org/)                                                                                                         | Metrics, clustering, and statistical utilities (BSD-3-Clause)                                    | [https://github.com/scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn)                 |
| [Matplotlib](https://matplotlib.org/) and [Seaborn](https://seaborn.pydata.org/)                                                                  | Publication-quality figures                                                                      | [https://github.com/matplotlib/matplotlib](https://github.com/matplotlib/matplotlib)                         |
| [Pillow](https://python-pillow.org/)                                                                                                              | Image loading and processing                                                                     | [https://github.com/python-pillow/Pillow](https://github.com/python-pillow/Pillow)                           |
| [PyYAML](https://pyyaml.org/)                                                                                                                     | Configuration file parsing (MIT)                                                                 | [https://github.com/yaml/pyyaml](https://github.com/yaml/pyyaml)                                             |
| [split-folders](https://github.com/benediktrpeter/split-folders)                                                                                  | Automatic dataset partitioning                                                                   | [https://github.com/benediktrpeter/split-folders](https://github.com/benediktrpeter/split-folders)           |
| [tqdm](https://tqdm.github.io/)                                                                                                                   | Progress bars                                                                                    | [https://github.com/tqdm/tqdm](https://github.com/tqdm/tqdm)                                                 |
| [ftfy](https://ftfy.readthedocs.io/) and [regex](https://bitbucket.org/mrabarnett/mrab-regex)                                                     | Text normalization used by CLIP                                                                  | [https://github.com/rspeer/python-ftfy](https://github.com/rspeer/python-ftfy)                               |
| [psutil](https://github.com/giampaolo/psutil) and [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/)                                          | Resource monitoring (CPU, RAM, and GPU power)                                                    | [https://github.com/giampaolo/psutil](https://github.com/giampaolo/psutil)                                   |

License labels above are informational; the authoritative terms are always the license text shipped with each
upstream repository. If you redistribute this pipeline, you must comply with each dependency's license.

## Pretrained Model Weights

The pipeline optionally downloads pretrained weights (for example, DeiT, Swin, EVA02, ConvNeXt, and CLIP
checkpoints through `timm` and the model-zoo helpers). The weights are governed by the terms of their original
publishers, which are separate from the source-code licenses above. Users are responsible for verifying that
the terms of each checkpoint permit their intended use.

## Datasets

The pipeline operates on user-provided image datasets, and the documentation references public datasets (for
example, the Garbage Classification Dataset on Kaggle) purely as examples. When using any dataset, including
private or medical data, you must comply with the dataset's own license, citation requirements, and ethical or
privacy obligations. The dataset owners are not affiliated with, nor do they endorse, this project.

## Educational Resources

The curated video tutorials and articles linked in the [README](README.md) belong to their respective
creators and are referenced for educational purposes only.

## Documentation Surface

The repository's `docs/` directory renders
the [ReadTheDocs handbook](https://advanced-vision-architecture-classification-and-analysis-pipeline.readthedocs.io/)
and serves
the [GitHub Pages project site](https://hossambalaha.github.io/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/).
The Buy Me A Coffee
QR code shipped in `docs/qr-code.png` links to the author's support page.
