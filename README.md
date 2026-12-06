# multimodal-bird-vision

Multimodal deep learning on **CUB-200-2011** with captions: one CNN encoder, three tasks.

1. **Classification**: 200 bird species (encoder trained from scratch and with transfer learning), Milestone 1
2. **Colorization**: grayscale to color using the encoder as backbone, Milestone 2
3. **Captioning**: frozen encoder plus a sequence decoder, Milestone 2

CSE488 course project.

The integrated Milestone 1 branch is `integration/milestone1`. It combines the
data pipeline, EDA, scratch-CNN experiments, grid/random tuning, EfficientNet,
VGG-style CNN, and ResNet-50 experiments while preserving the original branch
histories. Classification training, evaluation, and prediction are implemented,
with Grad-CAM. Captioning (Task 2.2) is implemented on `feat/captioning`: see
[Captioning](#captioning-task-22). Colorization is developed on its own branch.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a CUDA build of PyTorch, follow https://pytorch.org/get-started/locally/ first, then install the rest.

Check that everything works with a few-second run on random data:

```bash
python -m src.cli train --config configs/debug.yaml
```

## Data

```bash
python -m src.cli prepare-data
```

This downloads `Multimodal-Fatima/CUB_train` and `CUB_test` from Hugging Face once and caches them under `data/cub/`. The data folder is chosen per environment from `paths` in `configs/base.yaml`, which has separate settings for local, Colab, and Kaggle.

## Usage

```bash
python -m src.cli list                                                     # registered tasks / models / trackers
python -m src.cli train    --config configs/cls_scratch.yaml
python -m src.cli train    --config configs/cls_scratch.yaml train.lr=1e-3 train.epochs=5   # override any key
python -m src.cli evaluate --config configs/cls_scratch.yaml --ckpt outputs/<run>/best.pt --split test
python -m src.cli predict  --config configs/cls_scratch.yaml --ckpt outputs/<run>/best.pt --image bird.jpg
```

Each run writes to `outputs/<run_name>_<timestamp>/`:
`config.yaml` (the resolved config plus git commit and hardware), `metrics.jsonl`, `summary.json`, and checkpoints.

## Classification (Task 1.2)

First check the whole pipeline on the real data (a minute or two, CPU is fine, nothing uploaded):

```bash
python -m src.cli train --config configs/cls_smoke.yaml
```

Then train the from-scratch baseline (on a GPU: Colab/Kaggle):

```bash
python -m src.cli train --config configs/cls_scratch.yaml run_name=scratch_v1
```

A training run writes to its folder:

| File | What it is |
|---|---|
| `best.pt` | weights with the best val accuracy (no optimizer state); uploaded to W&B at the end |
| `last.pt` | the latest epoch including optimizer/scheduler state, to resume |
| `training_curves.png` | train vs. val loss and accuracy |
| `metrics.jsonl`, `summary.json` | per-epoch metrics, best val accuracy and epoch |

On Colab, write outputs to Google Drive so they survive a disconnect, and resume from `last.pt`:

```bash
python -m src.cli train --config configs/cls_scratch.yaml paths.output_dir=/content/drive/MyDrive/bird-outputs
python -m src.cli train --config configs/cls_scratch.yaml paths.output_dir=/content/drive/MyDrive/bird-outputs --resume /content/drive/MyDrive/bird-outputs/<run>/last.pt
```

### ResNet-50 transfer learning

The selected frozen/light model achieved **69.64% test accuracy** and
**69.53% test macro-F1** across 5,794 images. See the
[four-trial experiment report](docs/resnet50_experiments.md) for configurations,
validation comparisons, final test metrics, the W&B run, and saved evidence.

### ResNet-50: fine-tune the final encoder stage

`configs/cls_resnet50_finetune.yaml` starts a new experiment from the frozen/light
baseline's `best.pt`. It trains only ResNet-50's `layer4` and the existing linear
classifier. Earlier stages keep their weights and BatchNorm statistics fixed.
The head starts at LR `1e-4`, layer4 at `1e-5`, with light augmentation, batch
size 16, and up to 15 epochs. Optimizer, schedule, epoch count and early-stopping
history start fresh; source model weights and buffers are loaded strictly.

The config points to this machine's trial-1 checkpoint. On another machine,
copy that checkpoint and override `train.init_checkpoint` with its location:

```bash
python -m src.cli train --config configs/cls_resnet50_finetune.yaml train.init_checkpoint=outputs/YOUR_BASELINE/best.pt
```

First check two batches without uploading, under a separate run name:

```bash
python -m src.cli train --config configs/cls_resnet50_finetune.yaml train.epochs=1 train.max_batches=2 tracker.name=local run_name=cls_resnet50_layer4_smoke
```

Then start the full fine-tuning experiment from the baseline (not the smoke run):

```bash
python -m src.cli train --config configs/cls_resnet50_finetune.yaml
```

To continue an interrupted fine-tuning run, use `--resume` with that run's
`last.pt`; resume takes precedence over `train.init_checkpoint`. Do not resume
the frozen baseline's optimizer into this experiment: its trainable parameters
differ. Checkpoints also retain the partial-unfreezing config for evaluation.
Select models on validation results and reserve the test set for final evaluation.

For the controlled follow-up with encoder BatchNorm running statistics fixed:

```bash
python -m src.cli train --config configs/cls_resnet50_finetune_bn_frozen.yaml
```

This starts again from the original frozen/light baseline, with the same
learning rates, light augmentation, batch size and 15-epoch budget as trial 3.
Only the BatchNorm behavior changes: running means/variances stay fixed in all
encoder stages, while layer4 weights (including BatchNorm scale/bias) and the
classifier remain trainable. `initial/val_acc`, `initial/val_loss` and
`initial/val_top5_acc` are logged before any updates. They are separate from
epoch metrics and do not change checkpoint selection or early-stopping rules.
Resumed runs skip this initial validation. A `train.max_batches` limit also
limits initial validation; omit it for the actual full-split comparison.

Experiments (each one is a separate tracked run):

```bash
python -m src.cli train --config configs/cls_scratch.yaml data.augment=none   run_name=scratch_aug-none
python -m src.cli train --config configs/cls_scratch.yaml data.augment=strong run_name=scratch_aug-strong
python -m src.cli train --config configs/cls_scratch.yaml model.params.blocks_per_stage=4 run_name=scratch_plain4
python -m src.cli train --config configs/cls_scratch_residual.yaml
```

Evaluate a trained model. Use `--split val` while developing, and the test set only for final numbers:

```bash
python -m src.cli evaluate --config configs/cls_scratch.yaml --ckpt outputs/<run>/best.pt --split test
```

This writes `metrics.json` (accuracy, top-5, macro precision/recall/F1), `predictions.csv` (one row per image),
`per_class.csv`, `confusion_matrix.png` and `top_confused.png`. Predict one image:

```bash
python -m src.cli predict --config configs/cls_scratch.yaml --ckpt outputs/<run>/best.pt --image bird.jpg
```

### Grad-CAM

Explain a checkpoint's predicted class without retraining:

```bash
python -m src.cli predict --config configs/cls_resnet50.yaml --ckpt outputs/cls_resnet50_frozen_20261029-034949/best.pt --image reports/gradcam/images/case01.png --gradcam --label 46 --output-dir outputs/gradcam
```

`--label` is the optional zero-based true class ID; this example is American
Goldfinch. `--gradcam-class ID` explains a chosen class instead of the prediction,
which lets you contrast a wrong prediction with the true species. The same
command supports scratch CNN and EfficientNet checkpoints by changing `--config`
and `--ckpt`; architecture and preprocessing are restored from the checkpoint.

Each call creates a unique directory containing the exact `input.png` crop,
`heatmap.npy`, colored `heatmap.png`, `overlay.png`, four-panel `comparison.png`,
and labeled `prediction.json`. Paths are returned in the CLI's JSON output.
Heatmaps align with the model crop, not a stretched version of the original image.

The implementation uses raw-logit gradients at the encoder's final spatial
feature map. A parameter-free `Identity` hook point leaves existing checkpoint
keys and predictions unchanged. Models remain in evaluation mode; no optimizer
is used, and hooks are removed after each call, including errors. Fully frozen
encoders are supported. See the [labeled comparison and verification report](docs/gradcam_analysis.md)
for all three trained models, correct/incorrect cases, limitations, and reproduction.

## Captioning (Task 2.2)

The visual encoder is **frozen**; a decoder learns to write a caption word by word from its
feature map (7 x 7 x 1280 for EfficientNet-B0, 14 x 14 x 512 for the scratch CNN). Three
decoders, each on both encoders:

| Config | Encoder | Decoder |
|---|---|---|
| `caption_lstm_attention.yaml` | EfficientNet-B0 (ImageNet = the frozen Milestone 1 encoder) | LSTM + attention (Show, Attend and Tell) |
| `caption_transformer.yaml` | EfficientNet-B0 | Transformer decoder (3 layers, 8 heads) |
| `caption_lstm.yaml` | EfficientNet-B0 | LSTM, image only as initial state (Show and Tell) |
| `caption_lstm_attention_scratch.yaml` | scratch residual CNN (Milestone 1) | LSTM + attention |
| `caption_transformer_scratch.yaml` | scratch residual CNN | Transformer |
| `caption_lstm_scratch.yaml` | scratch residual CNN | Show and Tell |
| `caption_smoke.yaml` | tiny, no download | quick CPU pipeline check |

Shared settings are in `configs/caption_base.yaml`. Captions use the vocabulary in
`configs/data/vocab.json` (1,495 words from the training split, see `src/data/captions.py`).

```bash
# Pipeline check on the real data (CPU, a few minutes, nothing uploaded)
python -m src.cli train --config configs/caption_smoke.yaml

# Train (GPU: about 12 min for the LSTM + attention on a Kaggle T4)
python -m src.cli train --config configs/caption_lstm_attention.yaml

# Scratch encoder: point to the Milestone 1 checkpoint (scratch_residual_cnn.pt on Drive,
# W&B artifact d4zbwocv-best_model); image size and normalization are read from it
python -m src.cli train --config configs/caption_lstm_attention_scratch.yaml \
    model.encoder.checkpoint=path/to/scratch_residual_cnn.pt

# Evaluate on the test split: BLEU-1..4, ROUGE-L, CIDEr-D (beam search, eval.beam_size=3)
python -m src.cli evaluate --config configs/caption_lstm_attention.yaml --ckpt outputs/<run>/best.pt --split test
python -m src.cli evaluate --config configs/caption_lstm_attention.yaml --ckpt outputs/<run>/best.pt --split test eval.beam_size=1   # greedy

# Caption one image (greedy and beam); --attention also saves where it looked for each word
python -m src.cli predict --config configs/caption_lstm_attention.yaml --ckpt outputs/<run>/best.pt --image bird.jpg
python -m src.cli predict --config configs/caption_lstm_attention.yaml --ckpt outputs/<run>/best.pt --image bird.jpg --beam-size 5 --attention
```

`--attention` works only with the attention LSTM. A caption checkpoint contains the encoder,
the decoder and the vocabulary, so `evaluate` and `predict` need nothing else.

**Training.** Teacher forcing with cross-entropy over real words (padding ignored), AdamW,
cosine schedule, label smoothing 0.1. Because the encoder is frozen and training images are not
augmented, its features are computed **once** and kept on the GPU (`data.cache_features`), and
every epoch uses **all 10 captions** of each image (`data.all_captions`: 53,900 pairs per epoch).
Every epoch the model also writes validation captions on its own (greedy); `best.pt` is the
epoch with the best validation CIDEr-D (`train.select_metric`).

**Outputs.** Training: `best.pt`, `last.pt` (resume with `--resume`), `training_curves.png`
(loss + BLEU-4 / ROUGE-L / CIDEr-D). Evaluation: `metrics.json`, `captions.csv` (generated
caption, CIDEr and 3 references per image), `examples_best.png`, `examples_worst.png`.

**Results** (test split, 5,794 images, beam 3; W&B project `deep_learning_birds/multimodal-bird-vision`):

| Encoder | Decoder | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Distinct words |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | **LSTM + attention** | **0.921** | **0.680** | **0.757** | **0.835** | **59** |
| EfficientNet-B0 | Transformer | 0.920 | 0.679 | 0.756 | 0.808 | 41 |
| EfficientNet-B0 | Show and Tell | 0.917 | 0.674 | 0.752 | 0.767 | 31 |
| Scratch CNN | LSTM + attention | 0.917 | 0.676 | 0.754 | 0.797 | 44 |
| Scratch CNN | Show and Tell | 0.917 | 0.670 | 0.751 | 0.752 | 34 |
| Scratch CNN | Transformer | 0.912 | 0.665 | 0.744 | 0.728 | 29 |
| EfficientNet-B0 | LSTM + attention, greedy | 0.910 | 0.585 | 0.683 | 0.623 | 86 |

Details, run ids and analysis: [`docs/captioning_results.md`](docs/captioning_results.md).

## Hyperparameter tuning (grid vs. random search)

Both searches tune `train.lr`, `train.weight_decay` and `model.dropout` on the scratch CNN with the
same budget: 18 trials of 15 epochs each, same data, seed and model (`configs/tune_base.yaml`).
Set `data.augment` there to the winner of the augmentation ablation first.

The trial lists are fixed in advance, so the team splits each search with `--shard k/n`.
With 4 members, each runs their slice of both searches (about 5 trials, roughly 40 minutes on a T4, per search):

```bash
python -m src.cli tune --config configs/tune_grid.yaml   --list            # show the planned trials
python -m src.cli tune --config configs/tune_grid.yaml   --shard 1/4 paths.output_dir=/content/drive/MyDrive/bird-outputs
python -m src.cli tune --config configs/tune_random.yaml --shard 1/4 paths.output_dir=/content/drive/MyDrive/bird-outputs
```

Member 2 uses `--shard 2/4`, and so on. Each trial is a normal W&B run named `tune_grid_v2_t03`, in the group
`tune_grid_v2` (or `tune_random_v2` for random search). Results are also appended to `<output_dir>/<tune.name>/results.jsonl`. If a session
disconnects, run the same command again: finished trials are skipped (`--rerun` forces them).
A trial that diverges (for example, a too-high learning rate) is recorded as failed and the search continues.

When all shards are done, compare the methods from W&B (any machine that is logged in):

```bash
python -m src.cli tune-report --config configs/tune_grid.yaml --config configs/tune_random.yaml
```

This writes to `reports/tuning/`:
- `tuning_trials.csv`: every trial,
- `tuning_comparison.json`: best score and values, trials to reach the best and to get within
  2 points of the overall best, failures, and total time per method,
- `tuning_comparison.png`: best-so-far curves and score vs. learning rate.

Finally, retrain the best values for the full 40 epochs, for example:
`python -m src.cli train --config configs/cls_scratch_residual.yaml train.lr=... train.weight_decay=... model.dropout=... run_name=scratch_tuned`.

## Weights & Biases tracking

The W&B tracker records configuration, metrics, summaries, checkpoint artifacts,
and figures. It also keeps the local JSON/YAML records described above. The
default tracker remains `local`; W&B is loaded only when selected.

First try the debug task offline (no login or upload):

```bash
python -m src.cli train --config configs/debug_wandb.yaml
```

For online tracking, authenticate in your terminal, then select online mode:

```bash
wandb login
python -m src.cli train --config configs/debug_wandb.yaml tracker.mode=online
```

The team workspace (`deep_learning_birds`) is set once in `configs/tracker_wandb.yaml`.
The classification configs include it, so those runs go to the team project once you are logged in.
Use `tracker.mode=offline` or `tracker.name=local` to run without uploading.
`WANDB_API_KEY` can be supplied through environment variables or Colab/Kaggle
secrets instead of interactive login. Never put API keys in configs or Git.

To enable tracking for another task, add the following to its YAML config:

```yaml
tracker:
  name: wandb
  project: multimodal-bird-vision
  mode: online              # online | offline | disabled
  # entity: YOUR_TEAM
  # group: scratch-baseline
  # tags: [classification, scratch]
  # notes: First baseline experiment
```

Classification and captioning support training, evaluation, and prediction. The debug task can check tracking. Task code uses
the existing `Tracker` interface: `log_metrics`, `log_summary`, `log_artifact`,
and `log_figure`. Figures appear as W&B images and downloadable artifacts.
The `step` argument is recorded as the `trainer/step` chart axis, independently
of W&B's internal counter, so logging figures between epochs does not skip
metrics. Exceptions inside the tracker context mark the W&B run as failed.

Offline W&B runs are stored under `outputs/<run>/wandb/`. To upload one later:

```bash
wandb sync outputs/<run>/wandb/offline-run-<timestamp>-<id>
```

Run tracking checks without downloading data or installing PyTorch:

```bash
pip install wandb pyyaml pytest
python -m pytest tests/test_wandb_tracker.py
```

## Project structure

```
configs/            YAML configs; each inherits from base.yaml via `defaults:`
notebooks/          experiments only + colab_runner.ipynb (not part of the final code)
src/
  cli.py            command line entry point
  config.py         YAML loading, inheritance, key=value overrides
  registry.py       name -> class registries (MODELS, DATASETS, TASKS, TRACKERS)
  tasks/            one Task class per project task (train / evaluate / predict)
  data/             datasets, transforms, augmentation
  models/           encoders, heads, colorizer, caption decoder
  training/         training loops
  evaluation/       metrics, benchmarking
  visualization/    plots, Grad-CAM
  tracking/         Tracker interface + implementations
  utils/            seeding, device, paths, checkpoints
outputs/            run outputs (not committed)
```

### Design

- **Registry / Factory**: models, tasks, and trackers register themselves by name (`@MODELS.register("scratch_cnn")`), and configs select them by that name. Adding an encoder means adding one file. The trainer and CLI stay unchanged.
- **Strategy**: trackers, and later losses and augmentations, are interchangeable objects behind one interface.
- **Dependency inversion**: training code depends on the abstract `Tracker`, not on a specific tool.
- **Task interface**: the CLI calls `train / evaluate / predict` on whichever `Task` is selected, so Milestone 2 tasks plug in without changing it.

## How to add a model

```python
# src/models/scratch_cnn.py
from torch import nn
from src.registry import MODELS

@MODELS.register("scratch_cnn")
class ScratchCNN(nn.Module):
    def __init__(self, depth=4, width=64, dropout=0.3, num_classes=200): ...
```

Import it in `src/models/__init__.py`, then set `model.name: scratch_cnn` in a config.

## Team workflow

- Create one branch per task (`feat/eda-captions`, `feat/gradcam`) from `integration/milestone1`. Open a PR back into that integration branch and get one review.
- Commit from **your own** GitHub account, in small and frequent commits.
- Notebooks are for experiments only. Final code lives in `src/` and runs through the CLI.
- On Colab or Kaggle, use `notebooks/colab_runner.ipynb`: clone, install, run the CLI.

Run the integrated code checks locally before starting a new feature:

```bash
python -m pytest tests -q -p no:cacheprovider
python -m src.cli list
```
