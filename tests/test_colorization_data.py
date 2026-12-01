"""Colorization data: Lab conversion, normalization, alignment, exclusions and loaders."""

import csv

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from src.config import load_config
from src.data.colorization import (CUBColorizationDataset, build_colorization_dataloaders,
                                   build_colorization_transform, gray_file_names, lab_to_rgb,
                                   rgb_to_lab_tensors)
from src.data.download import load_cub
from src.utils.paths import PROJECT_ROOT


def solid(colours) -> Image.Image:
    """A 1 x N image with one pixel per colour."""
    return Image.fromarray(np.array([colours], dtype=np.uint8))


def test_rgb_to_lab_and_back_gives_the_same_picture():
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8))
    L, ab = rgb_to_lab_tensors(image)
    assert L.shape == (1, 16, 20) and ab.shape == (2, 16, 20)
    assert L.dtype == ab.dtype == torch.float32
    back = lab_to_rgb(L, ab)
    assert back.shape == (3, 16, 20)
    original = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    assert (back - original).abs().max() < 0.005


def test_normalized_values_stay_inside_minus_one_and_one_for_every_extreme_colour():
    corners = [(r, g, b) for r in (0, 255) for g in (0, 255) for b in (0, 255)]
    L, ab = rgb_to_lab_tensors(solid(corners))
    assert L.min() >= -1 and L.max() <= 1
    assert ab.abs().max() <= 1
    assert torch.isclose(L.min(), torch.tensor(-1.0), atol=1e-3)   # black
    assert torch.isclose(L.max(), torch.tensor(1.0), atol=1e-3)    # white


def test_a_gray_pixel_has_no_colour():
    L, ab = rgb_to_lab_tensors(solid([(128, 128, 128)] * 4))
    assert ab.abs().max() < 0.005


def test_lab_conversion_is_per_pixel_so_flipping_before_or_after_is_the_same():
    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, size=(12, 14, 3), dtype=np.uint8))
    L, ab = rgb_to_lab_tensors(image)
    L_flip, ab_flip = rgb_to_lab_tensors(ImageOps.mirror(image))
    assert torch.allclose(L.flip(-1), L_flip, atol=1e-5)
    assert torch.allclose(ab.flip(-1), ab_flip, atol=1e-5)


def test_lab_to_rgb_handles_batches_and_clips_impossible_colours():
    L = torch.full((2, 1, 4, 4), -0.6)       # dark
    ab = torch.full((2, 2, 4, 4), 1.0)       # strongly saturated: outside the sRGB gamut
    rgb = lab_to_rgb(L, ab)
    assert rgb.shape == (2, 3, 4, 4)
    assert torch.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1
    assert lab_to_rgb(L[0], ab[0]).shape == (3, 4, 4)


def test_the_transform_has_no_colour_changes_and_validates_its_options():
    train = build_colorization_transform(True, 32, "light")
    forbidden = (T.ColorJitter, T.RandomErasing, T.RandomRotation, T.Normalize)
    assert not any(isinstance(step, forbidden) for step in train.transforms)
    assert not any(isinstance(s, T.RandomVerticalFlip) for s in train.transforms)
    with_vflip = build_colorization_transform(True, 32, "light", vertical_flip=True)
    assert any(isinstance(s, T.RandomVerticalFlip) for s in with_vflip.transforms)
    with pytest.raises(ValueError, match="strong"):
        build_colorization_transform(True, 32, "strong")


def test_l_and_ab_come_from_the_same_crop_and_flip(fake_cub):
    hf = load_cub(fake_cub.root / "data", "train")
    tf = build_colorization_transform(True, 32, "light")
    ds = CUBColorizationDataset(hf, None, tf)
    geometry = T.Compose(tf.transforms[:-1])     # everything before the Lab conversion
    image = hf[0]["image"].convert("RGB")
    torch.manual_seed(5)
    expected = torch.from_numpy(np.array(geometry(image))).permute(2, 0, 1).float() / 255
    torch.manual_seed(5)                         # same random crop and flip
    L, ab = ds[0]
    assert (lab_to_rgb(L, ab) - expected).abs().max() < 0.02


def test_dataset_items_and_skipped_images(fake_cub):
    hf = load_cub(fake_cub.root / "data", "train")
    eval_tf = build_colorization_transform(False, 32)
    full = CUBColorizationDataset(hf, None, eval_tf)
    L, ab = full[0]
    assert L.shape == (1, 32, 32) and ab.shape == (2, 32, 32)
    assert all(torch.equal(a, b) for a, b in zip(full[0], full[0]))   # evaluation is deterministic

    skipped = full.file_names[3]
    smaller = CUBColorizationDataset(hf, None, eval_tf, skip_names=[skipped])
    assert len(smaller) == len(full) - 1 and skipped not in smaller.file_names


def test_gray_file_names_reads_the_eda_tables(tmp_path):
    with open(tmp_path / "image_info_train.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "mode", "file_name"])
        writer.writerows([[0, "RGB", "a.jpg"], [1, "L", "b.jpg"], [2, "RGB", "c.jpg"], [3, "L", "d.jpg"]])
    assert gray_file_names("train", tmp_path) == ["b.jpg", "d.jpg"]
    # the committed tables: 4 grayscale originals in each real split
    assert len(gray_file_names("train")) == len(gray_file_names("test")) == 4


def test_loaders_give_normalized_batches_with_disjoint_train_and_val(fake_cub):
    cfg = load_config(PROJECT_ROOT / "configs" / "base.yaml", fake_cub.overrides + ["data.augment=light"])
    loaders = build_colorization_dataloaders(cfg)
    assert set(loaders) == {"train", "val", "test"}
    sizes = {name: len(loader.dataset) for name, loader in loaders.items()}
    assert sizes == {"train": 16, "val": 8, "test": 12}      # the fake dataset's split
    assert not set(loaders["train"].dataset.file_names) & set(loaders["val"].dataset.file_names)
    L, ab = next(iter(loaders["train"]))
    assert L.shape == (4, 1, 32, 32) and ab.shape == (4, 2, 32, 32)
    assert L.min() >= -1 and L.max() <= 1 and ab.abs().max() <= 1
