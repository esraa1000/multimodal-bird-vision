"""Small image helpers for the demo API: tensors/arrays -> base64 PNG data URLs."""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def to_data_url(image: Image.Image, fmt: str = "PNG", quality: int = 90) -> str:
    buffer = io.BytesIO()
    if fmt == "JPEG":
        image.convert("RGB").save(buffer, fmt, quality=quality)
    else:
        image.save(buffer, fmt)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def rgb_array_to_image(array: np.ndarray) -> Image.Image:
    """``(H, W, 3)`` float in [0, 1] -> PIL image."""
    return Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8))


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """``(3, H, W)`` float in [0, 1] -> PIL image."""
    return rgb_array_to_image(tensor.detach().float().cpu().permute(1, 2, 0).numpy())


def colormap(values: np.ndarray, name: str = "jet", vmin: float | None = None,
             vmax: float | None = None) -> Image.Image:
    """2-D array -> RGB image with a matplotlib colormap."""
    values = np.asarray(values, dtype=np.float32)
    lo = float(values.min()) if vmin is None else vmin
    hi = float(values.max()) if vmax is None else vmax
    scaled = (values - lo) / max(hi - lo, 1e-8)
    rgba = colormaps[name](np.clip(scaled, 0, 1))
    return Image.fromarray((rgba[..., :3] * 255).astype(np.uint8))


def overlay(base: Image.Image, heat: np.ndarray, alpha: float = 0.5, cmap: str = "jet") -> Image.Image:
    """Heat map (any size, values in [0, 1]) upsampled smoothly and blended over ``base``."""
    heat = np.asarray(heat, dtype=np.float32)
    heat = heat / max(float(heat.max()), 1e-8)
    up = Image.fromarray((heat * 255).astype(np.uint8)).resize(base.size, Image.BICUBIC)
    colored = colormap(np.asarray(up) / 255.0, cmap, 0.0, 1.0)
    return Image.blend(base.convert("RGB"), colored, alpha)


def upscale(image: Image.Image, size: int = 224) -> Image.Image:
    """Nearest-neighbour upscaling, so a 7x7 grid stays visibly a grid."""
    return image.resize((size, size), Image.NEAREST)
