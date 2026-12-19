# Multimodal Bird Vision

Deep learning on bird photos from **CUB-200-2011**: one image encoder, three tasks.

| Task | What it does | Milestone |
|---|---|---|
| **Classification** | Names the species (200 classes) | 1 |
| **Colorization** | Turns a grayscale photo back into color | 2 |
| **Captioning** | Writes a sentence describing the bird | 2 |

Each task can use an encoder **trained from scratch** or a **pretrained** one (EfficientNet-B0, ResNet-50).
CSE488 Deep Learning course project, Ain Shams University.

**Contents:** [Results](#results) · [Quick start](#quick-start) · [Commands](#commands) ·
[Tasks](#tasks) · [Demo web app](#demo-web-app) · [Experiment tracking](#experiment-tracking) · [Repository layout](#repository-layout) ·
[Contributing](#contributing)

---

## Results

All numbers are on the official CUB-200-2011 test set. Models were chosen on the validation split.

**Classification** (5,794 images)

| Model | Top-1 accuracy | Top-5 accuracy | Macro-F1 |
|---|---:|---:|---:|
| **EfficientNet-B0** (frozen, MLP head) | **78.62%** | **95.18%** | **78.63%** |
| ResNet-50 (frozen) | 69.64% | 91.70% | 69.53% |
| Scratch residual CNN | 62.24% | 84.60% | 61.91% |

**Colorization** (5,790 color images)

| Model | PSNR (dB) ↑ | SSIM ↑ | RGB MAE ↓ |
|---|---:|---:|---:|
| **EfficientNet-B0 + U-Net** | **24.22** | **0.931** | **0.045** |
| Scratch CNN + U-Net | 23.71 | 0.928 | 0.049 |
| DDColor (published, not trained on CUB) | 22.72 | 0.918 | 0.053 |

**Captioning** (5,794 images, 10 human captions each)

| Model | BLEU-4 | ROUGE-L | CIDEr-D |
|---|---:|---:|---:|
| **EfficientNet-B0 + LSTM with attention** | **0.682** | **0.758** | **0.841** |
| EfficientNet-B0 + Transformer | 0.680 | 0.757 | 0.817 |
| EfficientNet-B0 + LSTM | 0.678 | 0.755 | 0.795 |
| BLIP (published, not trained on CUB) | 0.075 | 0.323 | 0.034 |

More detail: [captioning results](docs/captioning_results.md) ·
[colorization results](reports/colorization/final_test/README.md) ·
[benchmarks against published models](reports/benchmarks/README.md) ·
[ResNet-50 experiments](docs/resnet50_experiments.md) · [Grad-CAM analysis](docs/gradcam_analysis.md)

**Trained models** (checkpoints, too large for GitHub), on Google Drive:
[folder 1](https://drive.google.com/drive/folders/1z1Yoez-_Llp7vAzfIslgnC8214gfoEji?usp=drive_link) ·
[folder 2](https://drive.google.com/drive/folders/1NjkXRbL_2EvemKLqLQ-XHMJrDh6chrkS?usp=drive_link)

---

## Quick start

**1. Install** (Python 3.10+). For GPU training, install the CUDA build of PyTorch first
([instructions](https://pytorch.org/get-started/locally/)).

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Linux / macOS
pip install -r requirements.txt
```

**2. Check the install** with a few-second run on random data:

```bash
python -m src.cli train --config configs/debug.yaml
```

**3. Download the data** (once, from Hugging Face; cached in `data/cub/`):

```bash
python -m src.cli prepare-data
```

The data folder is chosen automatically for local, Colab and Kaggle runs (`paths` in `configs/base.yaml`).

**4. Train something small** on the real data (a minute or two, CPU is fine):

```bash
python -m src.cli train --config configs/cls_smoke.yaml
```

---

## Commands

Everything runs through one command line tool. Choose the task and model with a config file.

```bash
python -m src.cli train    --config <config.yaml>
python -m src.cli evaluate --config <config.yaml> --ckpt <run>/best.pt --split test
python -m src.cli predict  --config <config.yaml> --ckpt <run>/best.pt --image bird.jpg
python -m src.cli list                      # available tasks, models and trackers
```

- **Change any setting** by adding `key=value` at the end, for example `train.lr=1e-3 train.epochs=5`.
- **Resume** an interrupted run with `--resume <run>/last.pt`.
- **Run without Weights & Biases** by adding `tracker.name=local`.
- Use `--split val` while developing. Use the test set only for final numbers.

Every run writes a folder `outputs/<run_name>_<timestamp>/`:

| File | Contents |
|---|---|
| `config.yaml` | The exact settings used, plus git commit and hardware |
| `best.pt` / `last.pt` | Best checkpoint (on validation) / latest checkpoint, for resuming |
| `metrics.jsonl`, `summary.json` | Metrics per epoch and the final summary |
| `training_curves.png` | Training and validation curves |

---

## Tasks

### Classification

| Config | Model |
|---|---|
| `cls_scratch.yaml`, `cls_scratch_residual.yaml` | CNN trained from scratch |
| `cls_vgg.yaml` | VGG-style CNN trained from scratch |
| `cls_resnet50.yaml`, `cls_resnet50_finetune*.yaml` | ResNet-50, frozen or fine-tuned |
| `cls_efficientnet*.yaml` | EfficientNet-B0 |

```bash
python -m src.cli train    --config configs/cls_resnet50.yaml
python -m src.cli evaluate --config configs/cls_resnet50.yaml --ckpt <run>/best.pt --split test
```

Evaluation saves accuracy, top-5, macro precision/recall/F1, per-class scores and a confusion matrix.

**Grad-CAM** shows which part of the image drove a prediction:

```bash
python -m src.cli predict --config configs/cls_resnet50.yaml --ckpt <run>/best.pt --image bird.jpg --gradcam
```

### Colorization

A U-Net decoder on top of a frozen encoder predicts the color channels (Lab *a* and *b*) from lightness.

| Config | Encoder |
|---|---|
| `color_scratch*.yaml` | Scratch residual CNN |
| `color_transfer*.yaml` | EfficientNet-B0 |

`*_perceptual` adds a perceptual loss and `*_finetune` also trains the last encoder stage. The final models
use `color_*_perceptual.yaml` with `train.perceptual_weight=0.02`. Their weights are in
[`checkpoints/colorization/`](checkpoints/colorization/).

```bash
python -m src.cli train   --config configs/color_transfer_perceptual.yaml train.perceptual_weight=0.02
python -m src.cli predict --config configs/color_transfer_perceptual.yaml --ckpt checkpoints/colorization/efficientnet_perceptual_002.pt --image bird.jpg
```

### Captioning

A frozen encoder feeds a decoder that writes the caption word by word.

| Config | Decoder |
|---|---|
| `caption_lstm.yaml` | LSTM (Show and Tell) |
| `caption_lstm_attention.yaml` | LSTM with attention (Show, Attend and Tell) |
| `caption_transformer.yaml` | Transformer |

The `*_scratch` versions use the scratch encoder; pass its checkpoint with
`model.encoder.checkpoint=/path/to/scratch_residual_cnn.pt`.

```bash
python -m src.cli train    --config configs/caption_lstm_attention.yaml
python -m src.cli evaluate --config configs/caption_lstm_attention.yaml --ckpt <run>/best.pt --split test
python -m src.cli predict  --config configs/caption_lstm_attention.yaml --ckpt <run>/best.pt --image bird.jpg --attention
```

`--attention` saves a map for every word showing where the model looked.

### Hyperparameter tuning

Grid search and random search over learning rate, weight decay and dropout for the scratch CNN:

```bash
python -m src.cli tune --config configs/tune_grid.yaml   --list        # show the planned trials
python -m src.cli tune --config configs/tune_random.yaml --shard 1/4   # run one quarter of the trials
python -m src.cli tune-report --config configs/tune_grid.yaml --config configs/tune_random.yaml
```

### Benchmarks against published models

DDColor (colorization) and BLIP (captioning) are scored with this project's own metrics on the same test
images. They need a GPU; [`notebooks/m2_benchmarks_kaggle.ipynb`](notebooks/m2_benchmarks_kaggle.ipynb)
runs them on Kaggle.

```bash
python scripts/benchmark_ddcolor.py --ddcolor-repo ../DDColor
python scripts/benchmark_blip.py all
python scripts/build_benchmark_report.py
```

**Full command reference** for every task, including fine-tuning, Colab and W&B setup:
[docs/usage.md](docs/usage.md).

---

## Demo web app

An interactive web page that runs the whole pipeline on **any image from the dataset** and shows every
intermediate step: preprocessing, encoder feature maps, Grad-CAM, the Lab color channels, word-by-word
caption decoding with attention maps, beam search, and the saved results.

**1. Install** (once): Python packages plus [Node.js](https://nodejs.org/) 20 or newer.

```bash
pip install fastapi "uvicorn[standard]"
cd demo/web
npm install
npm run build
cd ../..
```

**2. Put the checkpoints** listed in [`demo/models.json`](demo/models.json) in a folder, for example
`demo_models/`. Download them from the [Google Drive folders](#results) linked under Results. The colorization checkpoints are already in `checkpoints/colorization/`. Models that are
missing are simply hidden in the page.

**3. Start it** (the dataset must be downloaded with `python -m src.cli prepare-data`):

```bash
python -m demo.server --models-dir demo_models
```

Open http://127.0.0.1:8000. Add `--data-dir <folder>` if the dataset is not in `data/`.
Details: [demo/README.md](demo/README.md).

---

## Experiment tracking

Runs are logged to the team's Weights & Biases project (`deep_learning_birds/multimodal-bird-vision`).

```bash
wandb login                                                  # once
python -m src.cli train --config configs/debug_wandb.yaml    # offline test, nothing uploaded
```

On Colab or Kaggle, store the key as a secret named `WANDB_API_KEY`. Never put API keys in configs or Git.
Setup details are in the [usage guide](docs/usage.md#weights--biases-tracking).

---

## Repository layout

```
configs/          YAML settings for every experiment (each builds on base.yaml)
src/
  cli.py          the command line tool
  tasks/          classification, colorization, captioning (train / evaluate / predict)
  data/           datasets, transforms, augmentation
  models/         encoders, classifier heads, colorizer, caption decoders
  training/       training loops and losses
  evaluation/     metrics
  visualization/  plots, Grad-CAM, attention maps
  tracking/       Weights & Biases and local logging
scripts/          comparison and benchmark scripts
reports/          saved results, figures and tables
docs/             experiment write-ups and the usage guide
checkpoints/      selected model weights
demo/             demo web app (FastAPI backend + React interface in demo/web)
notebooks/        exploration and Colab/Kaggle runners (not part of the final code)
tests/            automated tests
```

**How the code is organized:** models, tasks and trackers register themselves by name
(`@MODELS.register("scratch_cnn")`), and configs select them by that name. Adding a model means adding one
file and importing it in `src/models/__init__.py`; the training code and command line stay unchanged.

---

## Contributing

- Branch from the current integration branch, open a pull request back into it, and get one review.
- Commit from your own GitHub account, in small commits.
- Notebooks are for experiments only. Final code lives in `src/` and runs through the command line.
- Run the tests before pushing:

```bash
python -m pytest tests -q
```
