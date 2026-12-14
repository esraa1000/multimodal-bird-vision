# Captioning results (Task 2.2)

Six models: three decoders on two frozen encoders. Each was trained once, with seed 42, on a
6 GB laptop GPU (RTX 3050).

## Setup

| Item | Value |
|---|---|
| Encoders (frozen) | EfficientNet-B0 with ImageNet weights (identical to the Milestone 1 frozen transfer encoder), 49 positions × 1280; Milestone 1 scratch residual CNN, 196 positions × 512 |
| Decoders | LSTM; LSTM with additive attention; 3-layer Transformer |
| Data | 5,390 training, 599 validation, 5,794 test images; 10 captions each; vocabulary of 1,495 tokens built from the training split |
| Training | All 10 captions per epoch, batch 64, up to 15 epochs, label smoothing 0.1, early stopping on validation CIDEr-D (patience 4) |
| Decoding | Beam search, width 3, length penalty 0.7 |
| Metrics | BLEU-1 to 4 (corpus), ROUGE-L, CIDEr-D, each against all 10 references |

During training the best epoch of each model is chosen with greedy validation captions. The
best model overall is then chosen with beam-search validation scores. The test set is used
only to report the final numbers.

## Results

| Encoder | Decoder | Val CIDEr-D | Test BLEU-1 | Test BLEU-4 | Test ROUGE-L | Test CIDEr-D |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | **LSTM + attention** | **0.830** | 0.920 | **0.682** | **0.758** | **0.841** |
| EfficientNet-B0 | Transformer | 0.787 | 0.921 | 0.680 | 0.757 | 0.817 |
| EfficientNet-B0 | LSTM | 0.756 | 0.919 | 0.678 | 0.755 | 0.795 |
| Scratch CNN | LSTM + attention | 0.721 | 0.916 | 0.673 | 0.751 | 0.768 |
| Scratch CNN | Transformer | 0.711 | 0.917 | 0.667 | 0.749 | 0.757 |
| Scratch CNN | LSTM | 0.700 | 0.916 | 0.667 | 0.749 | 0.744 |
| *Same caption for every image* | | | 0.874 | 0.576 | 0.706 | 0.402 |

The last row gives every test image the most frequent training caption, "this bird has wings
that are brown and has a white belly". It is the score that needs no image at all.

![Test scores](../reports/captioning/comparison.png)

**Selected model:** LSTM with attention on EfficientNet-B0.

## How to read these numbers

- **BLEU and ROUGE-L are high for every model, and mostly for free.** The references are
  short and use the same words, and there are ten per image. One fixed sentence already
  reaches BLEU-4 0.576 and ROUGE-L 0.706.
- **CIDEr-D separates the models best**, because it gives little weight to phrases that every
  caption uses: 0.40 for the fixed sentence, 0.84 for the selected model.
- **The transfer encoder is better** than the scratch encoder with every decoder.
- **The decoders are close.** Attention comes first on both encoders, but the gaps are small
  and each model was trained once, so the order of two neighbours could change with another
  seed. The decoders also differ in size, learning rate, dropout and warm-up (see
  `configs/caption_*.yaml`), so this is not a controlled test of architecture alone.

## Main limitation: generic captions

The captions are correct in broad colour terms but rarely specific.

| Validation, 599 images | Different captions (greedy) | Different captions (beam 3) | CIDEr-D (greedy) | CIDEr-D (beam 3) |
|---|---|---|---|---|
| LSTM, EfficientNet-B0 | 184 | 48 | 0.557 | 0.756 |
| LSTM + attention, EfficientNet-B0 | 299 | 87 | 0.609 | 0.830 |
| Transformer, EfficientNet-B0 | 173 | 75 | 0.716 | 0.787 |

Beam search raises the scores but pushes the captions toward a few safe templates: the metrics
reward the common wording more than they reward detail. On the test set the selected model
writes 206 different captions for 5,794 images.

![The same birds, every model](../reports/captioning/same_images.png)

These six birds are evenly spaced through the test set, not hand-picked. Best and worst cases
of the selected model: [best](../reports/captioning/caption_lstm_attention/examples_best.png),
[worst](../reports/captioning/caption_lstm_attention/examples_worst.png).

Possible next steps, none tried here: unfreezing the last encoder stage, sampling-based
decoding, or training directly on CIDEr (self-critical sequence training).

## Other limitations

- The training loss uses label smoothing and the validation loss does not, so the two curves
  in `training_curves.png` are not directly comparable.
- CIDEr-D word weights come from the references of the evaluated split, so validation and test
  CIDEr-D are not on exactly the same scale.
- The metrics are our own implementation following the COCO formulas (BLEU from NLTK); they
  were not compared against `pycocoevalcap`, and captions are cleaned by our own tokenizer, so
  the numbers should not be compared directly with published ones.
- The Transformer's word embeddings are initialised at the same scale as its position
  embeddings (standard deviation 0.02). The effect of this was not measured separately.

## Reproduce

```bash
python -m src.cli train    --config configs/caption_lstm_attention.yaml tracker.name=local
python -m src.cli evaluate --config configs/caption_lstm_attention.yaml --ckpt <run>/best.pt --split val  tracker.name=local
python -m src.cli evaluate --config configs/caption_lstm_attention.yaml --ckpt <run>/best.pt --split test tracker.name=local
python scripts/compare_captioning.py      # needs all six models trained and evaluated
```

For the `*_scratch` configs add
`model.encoder.checkpoint=/path/to/scratch_residual_cnn.pt` to the training command.

## Files

`reports/captioning/` holds, for each model, its configuration, per-epoch metrics, training
curves, validation and test scores and every generated test caption; `comparison.csv` is the
full table. Checkpoints are too large for git: `reports/captioning/SHA256SUMS.txt` lists each
`best.pt`, its run folder under `outputs/` and its hash. These runs were logged locally, not
to Weights & Biases.
