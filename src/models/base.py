"""Encoder interface and the classifier built on top of it.

Every visual backbone (the CNN trained from scratch, a pretrained timm model)
is an :class:`Encoder`: image in, feature vector out. The classification head
is a separate module, so the same encoder can later feed the colorization
decoder and the caption decoder in Milestone 2.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module, ABC):
    """Image -> feature vector of length ``out_dim``."""

    out_dim: int
    # Only encoders that implement ``forward_multiscale`` fill these in: the channel
    # count and stride (input size / map size) of every skip map, high to low resolution.
    skip_channels: list[int]
    skip_strides: list[int]

    def __init__(self):
        super().__init__()
        # Parameter-free hook point after the encoder's spatial computation.
        # Identity leaves predictions and existing checkpoint state keys unchanged.
        self.feature_map = nn.Identity()

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C_in, H, W)`` -> last feature map ``(B, out_dim, h, w)``.

        Grad-CAM reads its gradients from this map, and image-to-image models
        decode from it.
        """

    def forward_multiscale(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """``(B, C_in, H, W)`` -> ``(skips, latent)`` for U-Net decoders and captioning.

        * ``skips``: feature maps larger than the latent, high to low resolution.
          ``skips[i]`` has ``skip_channels[i]`` channels and is ``skip_strides[i]``
          times smaller than the input.
        * ``latent``: the deepest map, ``(B, out_dim, h, w)``; identical to
          ``forward_features(x)``. Its global average pool is ``forward(x)``.

        Optional: an encoder that cannot provide skips keeps this default.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement forward_multiscale")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C_in, H, W)`` -> ``(B, out_dim)`` by global average pooling."""
        features = self.feature_map(self.forward_features(x))
        return torch.flatten(F.adaptive_avg_pool2d(features, 1), 1)


class Classifier(nn.Module):
    """Encoder + dropout + linear layer -> class logits."""

    def __init__(self, encoder: Encoder, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.out_dim, num_classes))
        self.encoder_frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    def freeze_encoder(self) -> None:
        """Train only the head (a "linear probe" on a pretrained encoder)."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder_frozen = True

    def train(self, mode: bool = True) -> "Classifier":
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()   # a frozen encoder keeps its BatchNorm statistics fixed
        return self
