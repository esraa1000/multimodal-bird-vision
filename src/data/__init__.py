"""Datasets, transforms and augmentation (owner: M2).

    from src.data import build_dataloaders
    loaders = build_dataloaders(cfg)   # {"train", "val", "test"} -> batches of (images, labels)

Colorization: ``build_colorization_dataloaders(cfg)`` gives batches of (L, ab); see
``src/data/colorization.py``.
"""

from src.data.colorization import build_colorization_dataloaders, lab_to_rgb
from src.data.loaders import build_dataloaders

__all__ = ["build_colorization_dataloaders", "build_dataloaders", "lab_to_rgb"]
