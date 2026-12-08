"""U-Net colorizer that takes normalized Lab lightness and predicts a and b."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.data.transforms import get_mean_std
from src.models.base import Encoder
from src.models.scratch_cnn import conv_bn_relu
from src.registry import MODELS


def grayscale_rgb(lightness: torch.Tensor) -> torch.Tensor:
    """Convert normalized Lab L to sRGB grayscale, without using the target ab."""
    y = (lightness.float() * 50 + 66) / 116
    linear = torch.where(y > 6 / 29, y.pow(3), 3 * (6 / 29)**2 * (y - 4 / 29))
    gray = torch.where(linear > 0.0031308, 1.055 * linear.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
                       12.92 * linear).clamp(0, 1)
    return gray.expand(-1, 3, -1, -1)


@MODELS.register("unet_colorizer")
class UNetColorizer(nn.Module):
    def __init__(self, encoder: Encoder, normalize: str, freeze_encoder: bool = True,
                 decoder_width: int = 128, trainable_encoder_stages: list[str] | None = None):
        super().__init__()
        self.encoder = encoder
        if freeze_encoder and trainable_encoder_stages:
            raise ValueError("Set model.freeze_encoder=false to select trainable encoder stages")
        self.encoder_eval = freeze_encoder or bool(trainable_encoder_stages)
        if self.encoder_eval:
            self.encoder.requires_grad_(False).eval()
        for name in trainable_encoder_stages or ():
            stage = self.encoder.get_submodule(name)
            if not any(True for _ in stage.parameters()):
                raise ValueError(f"Encoder stage has no trainable weights: {name}")
            stage.requires_grad_(True)
        mean, std = get_mean_std(normalize)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        channels = decoder_width
        self.project = nn.Conv2d(encoder.out_dim, channels, 1)
        self.blocks = nn.ModuleList()
        for skip in reversed(encoder.skip_channels):
            next_channels = max(channels // 2, 16)
            self.blocks.append(nn.Sequential(conv_bn_relu(channels + skip, next_channels),
                                             conv_bn_relu(next_channels, next_channels)))
            channels = next_channels
        self.output = nn.Conv2d(channels, 2, 3, padding=1)

    def train(self, mode: bool = True) -> UNetColorizer:
        super().train(mode)
        if self.encoder_eval:
            # Evaluation mode fixes BatchNorm running statistics while allowing gradients.
            self.encoder.eval()
        return self

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        x = (grayscale_rgb(lightness) - self.mean) / self.std
        skips, latent = self.encoder.forward_multiscale(x)
        x = self.project(latent)
        for block, skip in zip(self.blocks, reversed(skips), strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        # Predict at the finest decoder scale, then restore the original resolution.
        ab = F.interpolate(self.output(x), size=lightness.shape[-2:], mode="bilinear", align_corners=False)
        return ab.tanh()
