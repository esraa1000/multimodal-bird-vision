# Colorization trial results

The trial comparisons below use the same 599 CUB validation images. Each checkpoint was selected by mean validation PSNR. The grids show each model's output for the same grayscale inputs.

See the [final test handoff](final_test/README.md) for both selected checkpoints,
the results table on 5,790 held-out photos, and the final figures.

- [Perceptual weight comparison](perceptual_weight/comparison.csv) and [metric chart](perceptual_weight/validation_comparison.png). Open the [scratch CNN grid](perceptual_weight/scratch_matched_examples.png) or [EfficientNet-B0 grid](perceptual_weight/efficientnet_matched_examples.png).
- [Last-stage fine-tuning comparison](finetuning/comparison.csv) and [PSNR curves](finetuning/validation_psnr.png). Open the [scratch CNN grid](finetuning/scratch_matched_examples.png) or [EfficientNet-B0 grid](finetuning/efficientnet_matched_examples.png).
- [Color-weighted L1 comparison](weighted_l1/comparison.csv). Open the [scratch CNN grid](weighted_l1/scratch_matched_examples.png) or [EfficientNet-B0 grid](weighted_l1/efficientnet_matched_examples.png).

The two perceptual-weight 0.02 trials started from the corresponding frozen Milestone 1 encoder and a fresh decoder. Both ran for 30 epochs. To reproduce the training, use the matching config under `configs/`:

```bash
python -m src.cli train --config configs/color_scratch_perceptual.yaml device=cuda train.perceptual_weight=0.02 run_name=scratch_perceptual_002
python -m src.cli train --config configs/color_transfer_perceptual.yaml device=cuda train.perceptual_weight=0.02 run_name=efficientnet_perceptual_002
```

The prior EfficientNet 0.10 reference uses its best checkpoint from 21 logged epochs. The new 0.02 runs are recorded in W&B as [scratch](https://forge.coreweave.com/wandb/deep_learning_birds/multimodal-bird-vision/runs/y44vv4r5) and [EfficientNet](https://forge.coreweave.com/wandb/deep_learning_birds/multimodal-bird-vision/runs/0tfw6plo).

The fine-tuning trials started from the original L1 colorizers and compared ten extra epochs with a frozen encoder against ten with its last stage trainable. See the [project README](../../README.md#colorization-task-21) for commands and checkpoint setup.

The color-weighted trials used fresh decoders and frozen Milestone 1 encoders. The pixel weight increases with target Lab chroma and is capped at twice the gray-pixel weight. The comparison includes whole-image metrics and color error on vivid (Lab chroma ≥ 55) and neutral (Lab chroma ≤ 10) pixels. Each run folder includes its config, epoch metrics, summary, curves, example grid, and per-image validation scores.

The training runs are recorded in W&B as [scratch](https://forge.coreweave.com/wandb/deep_learning_birds/multimodal-bird-vision/runs/8qb3nob3) and [EfficientNet](https://forge.coreweave.com/wandb/deep_learning_birds/multimodal-bird-vision/runs/ew1tfq9u). The [training script](../../scripts/run_colorization_weighted_l1.ps1) uses the local Milestone 1 checkpoints. The [comparison script](../../scripts/compare_colorization_weighted_l1.py) reads local trial checkpoints and per-image validation results.
