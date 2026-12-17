"""L1 chroma loss with an optional frozen RGB feature loss."""

import torch
from torch import nn
from torch.nn import functional as F

from src.data.colorization import AB_SCALE, L_CENTER, L_SCALE
from src.data.transforms import get_mean_std


def lab_to_rgb_tensor(lightness: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Convert normalized D65 Lab to sRGB using differentiable PyTorch operations."""
    # Keep the small gamma and XYZ values in float32 even during mixed precision.
    with torch.autocast(lightness.device.type, enabled=False):
        a, b = ab.float().unbind(dim=1)
        y = (lightness[:, 0].float() * L_SCALE + L_CENTER + 16) / 116
        fxyz = torch.stack((y + a * (AB_SCALE / 500), y, (y - b * (AB_SCALE / 200)).clamp_min(0)), dim=1)
        delta = 6 / 29
        xyz = torch.where(fxyz > delta, fxyz.pow(3), 3 * delta**2 * (fxyz - 4 / 29))
        # Inverse sRGB matrix with the D65 reference white applied to XYZ.
        matrix = xyz.new_tensor([[3.2404813, -1.5371515, -0.4985363],
                                 [-0.9692549, 1.8759900, 0.0415559],
                                 [0.0556466, -0.2040413, 1.0573111]])
        white = xyz.new_tensor([0.95047, 1.0, 1.08883]).view(1, 3, 1, 1)
        linear = torch.einsum("ij,bjhw->bihw", matrix, xyz * white)
        gamma = 1.055 * linear.clamp_min(0.0031308).pow(1 / 2.4) - 0.055
        return torch.where(linear > 0.0031308, gamma, 12.92 * linear).clamp(0, 1)


class ColorLoss(nn.Module):
    def __init__(self, perceptual_weight: float = 0.0, *, color_weighted_l1: bool = False):
        super().__init__()
        if perceptual_weight < 0:
            raise ValueError("train.perceptual_weight must be non-negative")
        self.weight = perceptual_weight
        self.color_weighted_l1 = color_weighted_l1
        if self.weight:
            from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

            self.features = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1).features[:8]
            self.features.requires_grad_(False).eval()
            mean, std = get_mean_std("imagenet")
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, lightness, predicted_ab, target_ab):
        l1 = F.l1_loss(predicted_ab.float(), target_ab)
        loss = l1
        components = {"l1_ab": l1.detach()}
        if self.color_weighted_l1:
            # Chroma is normalized by 110. Cap the multiplier at 2 for C* >= 55.
            chroma = target_ab.norm(dim=1)
            weights = 1 + (chroma / 0.5).clamp(max=1)
            pixel_error = (predicted_ab.float() - target_ab).abs().mean(dim=1)
            loss = ((weights * pixel_error).sum(dim=(1, 2)) / weights.sum(dim=(1, 2))).mean()
            components["weighted_l1_ab"] = loss.detach()
        if not self.weight:
            return loss, components
        # Use the same feature network and color conversion on both images.
        with torch.no_grad():
            target = self.features((lab_to_rgb_tensor(lightness, target_ab) - self.mean) / self.std)
        predicted = self.features((lab_to_rgb_tensor(lightness, predicted_ab) - self.mean) / self.std)
        perceptual = F.l1_loss(predicted.float(), target.float())
        return loss + self.weight * perceptual, {**components, "perceptual": perceptual.detach()}
