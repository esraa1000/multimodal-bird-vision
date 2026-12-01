# Milestone 2 foundations: encoders and data

What the colorization and captioning code can rely on: the two selected encoders, the
multi-scale feature API, and the colorization and caption data loaders. Everything below was
checked with the unit tests (`python -m pytest tests -q -p no:cacheprovider`, 92 passing when
this note was written) and, where marked, on the real dataset and the real checkpoints.

## 1. Selected encoders

Chosen on validation accuracy (599 images). Test numbers are only the reported results.

| Role | Checkpoint (Drive: `DL_Milestone1_Models/final/`) | Val top-1 | Test top-1 | `data.normalize` | Encoder output |
|---|---|---|---|---|---|
| Transfer | `efficientnet_b0_frozen_mlp.pt` (EfficientNet-B0, ImageNet weights, frozen, MLP head) | 77.80% | 78.62% | `imagenet` | 1280 channels |
| Scratch | `scratch_residual_cnn.pt` (residual CNN, strong augmentation, up to 80 epochs) | 61.60% | 62.24% | `dataset` | 512 channels |

SHA-256 (matches `models.json` on Drive and `reports/gradcam/results.json`):

- `efficientnet_b0_frozen_mlp.pt`: `56b210aa7ab8191970b839225f5e6058b95cfa4100b469d2e682552869ed2e46`
- `scratch_residual_cnn.pt`: `bac1c513bb36add6e7b6072371b78c65e65d4d2ad40d1a29a605b96e6f881ee4`

Verified: both files load with `strict=True`, and `evaluate --split val` reproduces 77.80% and
61.60%. The transfer encoder was frozen during Milestone 1, so its weights are the ImageNet
weights; only the head was trained on birds. Both models use 224 x 224 input.

## 2. Encoder feature API

```python
skips, latent = encoder.forward_multiscale(x)     # x: (B, 3, H, W)
encoder.skip_channels, encoder.skip_strides, encoder.out_dim
```

- `skips`: feature maps larger than the latent, from high to low resolution.
  `skips[i]` is `(B, skip_channels[i], H / skip_strides[i], W / skip_strides[i])`.
- `latent`: the deepest map `(B, out_dim, h, w)`. It equals `encoder.forward_features(x)`; its
  global average pool equals `encoder(x)` (the pooled vector `(B, out_dim)`).
- `forward()` and `forward_features()` are unchanged, so classification, Grad-CAM and old
  checkpoints keep working. No parameters or state keys were added.

Shapes for a 224 x 224 input:

| Encoder | Skips (channels @ size) | Latent |
|---|---|---|
| Scratch residual CNN | 64 @ 112, 128 @ 56, 256 @ 28 | 512 @ 14 x 14 |
| EfficientNet-B0 | 16 @ 112, 24 @ 56, 40 @ 28, 112 @ 14 | 1280 @ 7 x 7 |

- No skip has full 224 resolution, so a U-Net decoder needs one last upsampling step to reach
  the input size (scratch: 4 upsamplings from the latent, EfficientNet-B0: 5). Build the decoder
  from `skip_channels`, not from fixed numbers.
- Captioning: the pooled vector `encoder(x)` or the spatial latent flattened to positions
  (14 x 14 = 196 for scratch, 7 x 7 = 49 for EfficientNet-B0).
- `ScratchCNN`, `VGGCNN` and `TimmEncoder` implement it. `TimmEncoder` keeps the maps whose
  stride is smaller than the final map's; skip shapes were also tested with ResNet-18.

## 3. Colorization data

```python
from src.data import build_colorization_dataloaders, lab_to_rgb
loaders = build_colorization_dataloaders(cfg)       # {"train", "val", "test"}
L, ab = next(iter(loaders["train"]))                # (B, 1, H, W), (B, 2, H, W), float32
rgb = lab_to_rgb(L, ab)                             # (B, 3, H, W) in [0, 1], on the CPU
```

- Lab colour: `L` is lightness (the grayscale input), `a` green to red, `b` blue to yellow.
- Normalization: `L` becomes `(L - 50) / 50` (range [-1, 1]); `ab` becomes `ab / 110` (every
  sRGB colour fits in [-1, 1]; photos of birds use only about [-0.55, 0.85]).
- `lab_to_rgb` undoes both; colours outside the sRGB gamut (a prediction can contain them) are
  clipped. Use it for figures and for PSNR / SSIM / MAE in RGB.
- Order of operations: crop and flip on the RGB image first, then convert to Lab, so `L` and `ab`
  always match pixel for pixel. No colour jitter, rotation fill or random erasing.
- Evaluation images: resize 256, centre crop 224 (same as classification). Training:
  `data.augment: light` (random crop 50 to 100% plus horizontal flip); `none` is the default;
  `data.vertical_flip: true` adds a vertical flip (off by default).
- The 4 grayscale original images in each split are left out (they have no colour target):
  train 5,386, val 599, test 5,790 images. Same split file as classification.
- Config keys: `data.split_file`, `img_size`, `batch_size`, `num_workers`, `augment`,
  `vertical_flip`, plus `seed` and `paths.*`.
- Speed: the RGB to Lab conversion costs about 30 ms per image (decoding about 3.5 ms), so
  use several `num_workers`.

## 4. Caption data

```python
from src.data import build_caption_dataloaders
from src.data.captions import Vocabulary, clean_caption, tokenize
loaders = build_caption_dataloaders(cfg)   # {"train", "val", "val_refs", "test_refs"}
vocab = Vocabulary.load()                  # configs/data/vocab.json
```

| Loader | Batch | Use |
|---|---|---|
| `train` | `images (B,3,H,W)`, `captions (B,T)` long, `lengths (B,)` long | one random caption per image, new each epoch, shuffled |
| `val` | same | the first caption of each image (never varies): validation loss |
| `val_refs`, `test_refs` | `images`, a list of B lists of 10 strings, a list of B file names | BLEU, ROUGE-L, figures, comparison with other models |

- A caption is `[<sos>, word ids..., <eos>]`, right-padded with `<pad>` (id 0) to the longest
  caption in the batch; `lengths` counts `<sos>` and `<eos>`. For teacher forcing use
  `captions[:, :-1]` as input and `captions[:, 1:]` as target.
- Vocabulary: 1,495 ids (`<pad>` 0, `<sos>` 1, `<eos>` 2, `<unk>` 3, then words by frequency),
  words seen at least 3 times in the **train split only**; captions longer than 32 words are cut
  (0.86% of training captions). The `<unk>` share is 0.34% of training and 0.38% of validation
  tokens. `len(vocab)` gives the embedding size.
- Reference strings are the full cleaned captions (not cut), exactly 10 per image.
- Cleaning (`clean_caption`): lowercase, broken replacement characters (U+FFFD) become spaces, `&`
  becomes "and", apostrophes are removed, other punctuation and hyphens become spaces, whitespace
  is collapsed, then the reviewed typo fixes in `configs/data/caption_fixes.csv` are applied.
  Apply `clean_caption` to any other text compared with the references.
- `configs/data/caption_fixes.csv` and `configs/data/vocab.json` belong together: change the
  fixes and the vocabulary must be rebuilt (`python -m src.data.captions`).
- Set `data.normalize` to match the encoder (`imagenet` for EfficientNet-B0, `dataset` for the
  scratch CNN). `data.augment` applies to `train` only and defaults to `none`.
- Sizes: train 5,390, val 599, test 5,794 images. Same split file as classification, and all
  images are kept (grayscale ones are converted to RGB).
- Config keys: `data.split_file`, `img_size`, `batch_size`, `num_workers`, `augment`,
  `normalize`, `vocab_file`, plus `seed` and `paths.*`.

## 5. Open points for the model owners

- The classification checkpoints expect 3-channel, normalized RGB input, while the colorization
  loader gives a 1-channel `L`. How to feed `L` to the encoder is not decided here.
- Whether the encoder is fine-tuned or frozen in each task is not decided here.
- Not verified: `data.normalize=dataset` with the caption loaders; training any model on these
  loaders (only loading and batching were checked).

## 6. Note: loading an encoder from a checkpoint

There is no shared helper for this. A Milestone 1 checkpoint holds a whole classifier (encoder
and head) and the configuration used to build it. The classification task rebuilds it like this
(`ClassificationTask._load` in `src/tasks/classification.py`); the snippet below loaded both
selected checkpoints:

```python
import copy, torch
from src.models import build_classifier

state = torch.load(path, map_location="cpu", weights_only=False)   # only open files you trust
model_cfg = copy.deepcopy(state["config"]["model"])
model_cfg["freeze_backbone"] = False
if "pretrained" in (model_cfg.get("params") or {}):
    model_cfg["params"]["pretrained"] = False          # the weights come from the file
classifier = build_classifier(model_cfg)
classifier.load_state_dict(state["model_state"])       # strict: a mismatch raises an error
encoder = classifier.encoder
preprocessing = state["config"]["data"]                # img_size and normalize used in training
```

To keep an encoder frozen, set `requires_grad` to False and keep it in `eval()` mode: BatchNorm
layers in train mode would otherwise change their running statistics. `Classifier.train()` does
this for classification; a model that wraps the encoder needs its own `train()` that puts the
encoder back in eval mode.
