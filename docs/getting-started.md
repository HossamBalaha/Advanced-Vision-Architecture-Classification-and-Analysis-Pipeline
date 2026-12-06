# Getting started

## What you are installing

A single Python environment (3.9 or newer) with the PyTorch scientific
stack. The heavy lifting — the Vision Transformers, the exotic
architectures, the optimizers — arrives through `requirements.txt`, the
OpenAI CLIP repository, and `timm`'s published weights. Nothing else is
needed: the pipeline runs locally, calls no paid APIs, and uploads
nothing.

```{tip} Five minutes or less
The minimal path is: create a virtual environment, install the
requirements, point `config.pytorch.yaml` at your dataset, run Phase 1.
Everything else on this page is depth for when you need it.
```

## 1. Set up the environment

```bash
# Create and activate a virtual environment.
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install the core requirements (CPU-safe; add the CUDA build below).
pip install -r requirements.txt

# Install OpenAI CLIP directly from the official repository.
pip install git+https://github.com/openai/CLIP.git

# GPU users: install the CUDA build of PyTorch instead.
# See https://pytorch.org/get-started/locally/ for the exact command.
```

The requirements file is an unversioned package list on purpose — the
pipeline teaches the current scientific stack. Pin exact versions in
your own environment when reproducibility demands it.

## 2. Organize a dataset

Two layouts are accepted, both under the `DataDir` key of
`config.pytorch.yaml`:

| Layout                      | Shape                                                                     | Behavior                                                                |
|-----------------------------|---------------------------------------------------------------------------|-------------------------------------------------------------------------|
| **Pre-split** (recommended) | `DataDir/train/<Class>/`, `DataDir/val/<Class>/`, `DataDir/test/<Class>/` | Used as-is.                                                             |
| **Flat**                    | `DataDir/<Class>/`                                                        | Auto-split 80/10/10 by the `DataSplit.Ratio` and `DataSplit.Seed` keys. |

Class names are resolved from the folder names and appear in every
figure and table — the generic `Class-<i>` naming is only a fallback.

## 3. Configure the pipeline

Open `config.pytorch.yaml` (the single configuration source every phase
reads through the one optional `--config` flag) and set the three
things a first run actually needs:

1. `DataDir` — your dataset root (replace the `/path/to/...`
   placeholder).
2. `OutputDir` — where results, models, and logs are written.
3. `ModelName` — the list of architectures for the experiment grid (start with one model and the shipped smoke-test
   settings).

Then verify the configuration before the first run:

```bash
# Validate the configuration structure, essential keys, and placeholders.
python scripts/VerifyConfig.py
```

The checker parses the YAML, confirms the essential keys and their
types, flags untouched `/path/to/...` placeholders, and warns about the
shipped one-epoch smoke-test defaults.

## 4. Run the first experiment

```bash
# Execute the main pipeline: the experiment grid over models, optimizers,
# losses, and seeds, with checkpointing and early stopping.
python Phase1_PyTorchPretrainedViTPipeline.py
```

Console output streams per-run metrics (`Weighted F1` is the default
statistic via the `StatMetric` key); artifacts land under `OutputDir`
per experiment folder: per-epoch histories, per-run metrics, confusion
matrices, and exported prediction tables.

```{note} It is deliberately slow on real data
The shipped configuration carries a one-epoch, five-images-per-class
smoke-test profile so a first run finishes in minutes on any laptop.
Raise `NumEpochs` and `MaxImagesPerClass` for a real training run.
```

## 5. Aggregate the results

```bash
# Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py

# Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

## 6. Go deeper

From here the phases chain automatically — each one resolves its inputs
from `RawResults.csv` and the experiment artifacts:

- **Explain your models:** Phase 3A/3B apply Grad-CAM, RISE, Integrated
  Gradients, and the full CAM suite to single images or the dataset.
- **Evaluate them:** calibration (Phase 4), robustness (Phase 5),
  embeddings (Phase 6), minority-class PR curves (Phase 7),
  cross-experiment statistics (Phase 8), efficiency profiling (Phase 9),
  and the post-hoc analysis phases (10–17).
- **Study the model zoo:** AltPhase 1 trains the full zoo per
  architecture; AltPhase 2 fuses the top-K members with six
  probability-level mechanisms.

The complete map — what every phase reads, writes, and needs — lives in
{doc}`The Phase Inventory <phases>`, where every phase also links to its own **dedicated documentation page** with the
full walkthrough (what it does, when
to run it, its inputs, outputs, and configuration keys). Every key of
`config.pytorch.yaml` — the training grid and every optional analysis
section — is described on the {doc}`Configuration Reference <configuration>`
page. The complete command walk-through lives in the repository's
[Commands.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/Commands.md).

## Troubleshooting

| Symptom                                                                    | Cause                                                            | Fix                                                                                                                                                                                              |
|----------------------------------------------------------------------------|------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `DataDir is still the repository placeholder` from `VerifyConfig.py`       | The configuration was never pointed at a real dataset.           | Set `DataDir` in `config.pytorch.yaml`.                                                                                                                                                          |
| `RuntimeError: can't create new thread at interpreter shutdown` on Windows | Legacy DataLoader worker cleanup — fixed in the current release. | Update to the latest release; the phases now call `Shutdown()` after the final loader use.                                                                                                       |
| CUDA errors on a CPU-only machine                                          | `Device` is set to `cuda`.                                       | Set `Device: "cpu"` (the checker warns about this too).                                                                                                                                          |
| Zero/odd GFLOPs or latency in Phase 16 outputs                             | A transient measurement failure.                                 | The phase auto-re-measures; see the release notes in [CHANGELOG.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/CHANGELOG.md). |
| Pretrained weight download failures                                        | Network or cache issues.                                         | Point `TORCH_HOME`/`HF_HOME` at a writable cache (see `.env.example`) and retry.                                                                                                                 |

More known issues and their workarounds are tracked in the repository's
[UPDATES.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline/blob/master/UPDATES.md).

## Appendix: inference example

A formal example demonstrating how to load the trained model for standard
inference, strictly adhering to the repository's coding standards:

```python
# Import the torch module for deep learning operations.
import torch

# Import the torchvision transforms module for image preprocessing.
from torchvision import transforms

# Import the PIL Image module for image loading and manipulation.
from PIL import Image

# Import the standard vision transformer model from the pipeline module.
from Phase1_PyTorchPretrainedViTPipeline import StandardViT


# Define the inference function for making predictions on a single image.
def RunInference(
  modelPath: str,
  imagePath: str,
  numClasses: int,
) -> None:
  # Load the saved model weights from the specified file path.
  modelStateDict = torch.load(modelPath, map_location="cpu")

  # Initialize the standard vision transformer architecture with the correct number of classes.
  model = StandardViT(numClasses=numClasses)

  # Load the state dictionary into the initialized model architecture.
  model.load_state_dict(modelStateDict)

  # Set the model to evaluation mode to disable dropout and batch normalization updates.
  model.eval()

  # Check if the model is successfully initialized and ready for inference.
  if (model is not None):
    # Print a success message to the console indicating the model is loaded.
    print("Model loaded successfully.")

  # Define the image preprocessing transform pipeline.
  transformPipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
  ])

  # Load the input image from the specified file path.
  inputImage = Image.open(imagePath).convert("RGB")

  # Apply the preprocessing transform pipeline to the input image.
  processedImage = transformPipeline(inputImage)

  # Add a batch dimension to the processed image tensor.
  batchedImage = processedImage.unsqueeze(0)

  # Perform the forward pass to obtain the model predictions.
  with torch.no_grad():
    # Get the raw output logits from the model.
    outputLogits = model(batchedImage)

  # Apply the softmax function to convert logits to probabilities.
  probabilities = torch.softmax(outputLogits, dim=1)

  # Get the predicted class index with the highest probability.
  predictedClass = torch.argmax(probabilities, dim=1).item()

  # Print the final predicted class to the console.
  print(f"Predicted class index: {predictedClass}")
```
