# Final colorization test

Both colorizers use L1 plus a perceptual loss weight of 0.02. Their checkpoints
were selected by mean PSNR on 599 validation images and evaluated on the same
5,790 held-out CUB photos.

| Encoder | Selected epoch | Validation PSNR ↑ | Test PSNR ↑ | Test SSIM ↑ | Test RGB MAE ↓ |
|---|---:|---:|---:|---:|---:|
| Scratch residual CNN | 28 | 23.774 dB | 23.714 dB | 0.92763 | 0.04879 |
| EfficientNet-B0 | 23 | 24.242 dB | 24.219 dB | 0.93110 | 0.04527 |

[Results CSV](comparison.csv) · [Paired image scores summary](paired_results.json)

![Grayscale, scratch CNN, EfficientNet-B0, and original photos side by side](matched_test_examples.png)

| Encoder | Training curves | Test examples | Per-image scores |
|---|---|---|---|
| Scratch | [Curves](scratch/training_curves.png) | [Fixed](scratch/examples.png) · [Highest PSNR](scratch/examples_best.png) · [Lowest PSNR](scratch/examples_worst.png) | [CSV](scratch/per_image.csv) |
| EfficientNet-B0 | [Curves](efficientnet/training_curves.png) | [Fixed](efficientnet/examples.png) · [Highest PSNR](efficientnet/examples_best.png) · [Lowest PSNR](efficientnet/examples_worst.png) | [CSV](efficientnet/per_image.csv) |

Download either checkpoint from GitHub using the file's download button.
The files include both encoder and decoder weights.

- [Scratch checkpoint](../../../checkpoints/colorization/scratch_perceptual_002.pt)
- [EfficientNet-B0 checkpoint](../../../checkpoints/colorization/efficientnet_perceptual_002.pt)
- [SHA-256 checksums](../../../checkpoints/colorization/SHA256SUMS.txt)

Run prediction from the repository root:

```bash
python -m src.cli predict --config configs/color_scratch_perceptual.yaml --ckpt checkpoints/colorization/scratch_perceptual_002.pt --image bird.jpg
python -m src.cli predict --config configs/color_transfer_perceptual.yaml --ckpt checkpoints/colorization/efficientnet_perceptual_002.pt --image bird.jpg
```
