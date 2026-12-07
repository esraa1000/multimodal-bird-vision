"""Colorization data: every bird photo becomes an ``(L, ab)`` pair in Lab colour space.

    from src.data.colorization import build_colorization_dataloaders, lab_to_rgb
    loaders = build_colorization_dataloaders(cfg)   # {"train", "val", "test"}
    L, ab = next(iter(loaders["train"]))            # (B, 1, H, W) and (B, 2, H, W)
    rgb = lab_to_rgb(L, ab)                         # (B, 3, H, W) in [0, 1], for figures and metrics

Lab separates brightness from colour: ``L`` is the lightness (what a grayscale photo
shows), ``a`` runs green to red and ``b`` blue to yellow. The colorization model gets
``L`` and predicts ``ab``.

Normalization (fixed constants, the same for every split, easy to undo):

* ``L`` in [0, 100]          ->  ``(L - 50) / 50``  in [-1, 1]
* ``a`` and ``b`` in about [-108, 98]  ->  ``ab / 110``, so every colour sRGB can produce
  lies inside [-1, 1] (a tanh output can reach all of them).

Geometry (crop, flip) is applied to the RGB image *before* the Lab conversion, so ``L``
and ``ab`` always describe exactly the same pixels. There is no colour jitter, rotation
fill or random erasing here, because they would change the target colours.

Config keys (``data`` section): split_file, img_size, batch_size, num_workers,
augment (none | light), vertical_flip (default false), plus ``seed`` and ``paths.*``.
"""

from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

from src.data.dataset import CUBDataset
from src.data.download import load_cub
from src.registry import DATASETS
from src.utils.paths import PROJECT_ROOT, get_data_dir, resolve_path
from src.utils.seed import seed_worker

L_CENTER, L_SCALE = 50.0, 50.0   # L: 0..100 -> -1..1
AB_SCALE = 110.0                 # ab: about -108..98 -> about -1..0.9

EDA_DIR = PROJECT_ROOT / "reports" / "eda"


def rgb_to_lab_tensors(image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB PIL image -> normalized ``(L, ab)`` tensors.

    Returns ``L`` of shape ``(1, H, W)`` and ``ab`` of shape ``(2, H, W)``, both float32.
    """
    from skimage import color   # imported here so the classification code does not need it

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    lab = torch.from_numpy(color.rgb2lab(rgb)).permute(2, 0, 1)       # (3, H, W), float32
    return (lab[:1] - L_CENTER) / L_SCALE, lab[1:] / AB_SCALE


def lab_to_rgb(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Undo the normalization and convert back to RGB, e.g. to show or score a prediction.

    ``L`` is ``(..., 1, H, W)`` and ``ab`` is ``(..., 2, H, W)`` (a single image or a batch).
    Returns float32 ``(..., 3, H, W)`` on the CPU with values in [0, 1]. Colours outside
    the sRGB gamut (a prediction can ask for them) are clipped to the nearest valid value.
    """
    from skimage import color

    lab = torch.cat([L * L_SCALE + L_CENTER, ab * AB_SCALE], dim=-3)   # (..., 3, H, W)
    lab = lab.detach().cpu().double().numpy()
    with warnings.catch_warnings():
        # skimage warns whenever it clips an impossible colour; that is expected for
        # predictions, so keep the evaluation logs readable
        warnings.simplefilter("ignore", UserWarning)
        rgb = color.lab2rgb(np.moveaxis(lab, -3, -1))                  # channels last, clipped
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(rgb, -1, -3))).float()


class RgbToLab:
    """Transform step: PIL image -> ``(L, ab)``. A class (not a lambda) so DataLoader
    worker processes on Windows can pickle it."""

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return rgb_to_lab_tensors(image)


def build_colorization_transform(train: bool, img_size: int = 224, augment: str = "none",
                                 vertical_flip: bool = False) -> Callable:
    """PIL image -> ``(L, ab)``. Only geometry is random; colours are never touched."""
    if not train or augment == "none":
        # same resize + centre crop as classification, so every model sees the same pixels
        steps = [T.Resize(round(img_size * 256 / 224)), T.CenterCrop(img_size)]
    elif augment == "light":
        steps = [T.RandomResizedCrop(img_size, scale=(0.5, 1.0)), T.RandomHorizontalFlip()]
        if vertical_flip:
            steps.append(T.RandomVerticalFlip())
    else:
        raise ValueError(f"Unknown augment '{augment}' for colorization. Use 'none' or 'light'.")
    return T.Compose(steps + [RgbToLab()])


def gray_file_names(split: str, info_dir: str | Path | None = None) -> list[str]:
    """Images that are grayscale originals (mode ``L``): they have no colour to learn.

    Read from the EDA tables ``image_info_<split>.csv`` (4 per split).
    """
    path = Path(info_dir or EDA_DIR) / f"image_info_{split}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return [row["file_name"] for row in csv.DictReader(f) if row["mode"] == "L"]


@DATASETS.register("cub_colorization")
class CUBColorizationDataset(CUBDataset):
    """Returns ``(L, ab)``: ``(1, H, W)`` and ``(2, H, W)`` float32, normalized.

    Same arguments as :class:`CUBDataset` (the species label is dropped), plus
    ``skip_names``: file names to leave out (the grayscale originals). ``file_names``
    lists the images kept, in order, so a figure can name each sample.
    """

    def __init__(self, hf_dataset, file_names: list[str] | None = None,
                 transform: Callable | None = None, skip_names=()):
        names = list(hf_dataset["file_name"]) if file_names is None else list(file_names)
        skip = set(skip_names)
        super().__init__(hf_dataset, [n for n in names if n not in skip], transform)

    def __getitem__(self, i: int):
        (L, ab), _label = super().__getitem__(i)   # the transform returns the (L, ab) pair
        return L, ab


def build_colorization_dataloaders(cfg) -> dict[str, DataLoader]:
    """``{"train", "val", "test"}`` loaders of ``(L, ab)`` batches, same splits as classification."""
    d = cfg.data
    with open(resolve_path(d.get("split_file", "configs/data/split_seed42.json")), encoding="utf-8") as f:
        split = json.load(f)

    img_size = d.get("img_size", 224)
    train_tf = build_colorization_transform(True, img_size, d.get("augment", "none"),
                                            d.get("vertical_flip", False))
    eval_tf = build_colorization_transform(False, img_size)

    data_dir = get_data_dir(cfg.get("paths", {}))
    train_hf = load_cub(data_dir, "train")
    test_hf = load_cub(data_dir, "test")
    gray_train = gray_file_names("train")   # val is carved from the train split too
    gray_test = gray_file_names("test")

    datasets = {
        "train": CUBColorizationDataset(train_hf, split["train"], train_tf, gray_train),
        "val": CUBColorizationDataset(train_hf, split["val"], eval_tf, gray_train),
        "test": CUBColorizationDataset(test_hf, None, eval_tf, gray_test),
    }

    generator = torch.Generator().manual_seed(cfg.get("seed", 42))
    workers = int(d.get("num_workers", 2))
    # Windows spawns a full Python process per worker. Keep the validation
    # and test loaders smaller because their workers can coexist with train.
    eval_workers = int(d.get("eval_num_workers", workers))
    return {
        name: DataLoader(
            ds,
            batch_size=d.get("batch_size", 64),
            shuffle=(name == "train"),
            num_workers=workers if name == "train" else eval_workers,
            persistent_workers=bool(d.get("persistent_workers", False)
                                    and (workers if name == "train" else eval_workers)),
            worker_init_fn=seed_worker,
            generator=generator,
            pin_memory=torch.cuda.is_available(),
        )
        for name, ds in datasets.items()
    }
