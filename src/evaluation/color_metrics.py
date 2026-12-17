"""Per-image colorization scores on aligned RGB tensors in [0, 1]."""

import torch


def rgb_errors(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    error = (predicted - target).flatten(1)
    mse = error.square().mean(dim=1)
    # Finite 120 dB cap for exact matches keeps JSON and tracker values valid.
    return {"psnr": -10 * mse.clamp_min(1e-12).log10(), "mae": error.abs().mean(dim=1)}


def rgb_ssim(predicted: torch.Tensor, target: torch.Tensor) -> list[float]:
    from skimage.metrics import structural_similarity

    return [float(structural_similarity(y, x, data_range=1.0, channel_axis=0,
                                        gaussian_weights=True, use_sample_covariance=False))
            for x, y in zip(predicted.cpu().numpy(), target.cpu().numpy(), strict=True)]
