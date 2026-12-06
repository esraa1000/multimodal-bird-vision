"""Where the caption trainer gets its batches: encoder features ("memory") + caption ids.

Two providers with the same interface:

* :class:`CachedCaptionBatches` (default, ``data.cache_features: true``): the encoder is frozen and
  the training images are not augmented, so an image always gives the same features. They are
  computed **once** before training and kept (fp16) on the GPU; every epoch then only runs the
  decoder. EfficientNet-B0: 5,390 x 49 x 1280 x 2 bytes = 0.68 GB; scratch CNN 196 x 512: 1.08 GB.
* :class:`OnTheFlyCaptionBatches`: runs the encoder on every batch. Used automatically when
  ``data.augment`` is not ``none`` (augmented images change every epoch, so they cannot be cached).

``data.all_captions: true`` (default) trains on **every** (image, caption) pair each epoch:
10 x 5,390 = 53,900 pairs instead of one random caption per image (5,390). The model sees all
ten human descriptions of each bird every epoch, so it learns more varied language per epoch.

Interface (all yield tensors on ``device``):

    provider.train_batches(epoch)  -> (memory (B, N, C), captions (B, T))   shuffled
    provider.val_batches()         -> (memory, captions)                    first caption per image
    provider.val_ref_batches()     -> (memory, references, file_names)      for BLEU / CIDEr
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.caption_dataset import CUBCaptionDataset


def _images_only(batch):
    return torch.stack([item[0] for item in batch])


def _pad(id_lists: list[list[int]], pad_id: int = 0) -> torch.Tensor:
    out = torch.full((len(id_lists), max(map(len, id_lists))), pad_id, dtype=torch.long)
    for row, ids in enumerate(id_lists):
        out[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def _trim(captions: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Drop the columns that are padding in every row of this batch."""
    longest = int((captions != pad_id).sum(dim=1).max())
    return captions[:, :longest]


class _CaptionIndex:
    """Which (image, caption) pairs an epoch trains on."""

    def __init__(self, dataset: CUBCaptionDataset, all_captions: bool, seed: int):
        self.ids = dataset.ids                                # [image][caption] -> id list
        self.all_captions = all_captions
        self.seed = seed
        self.pairs = [(i, k) for i, caps in enumerate(self.ids) for k in range(len(caps))]
        self.captions = _pad([self.ids[i][k] for i, k in self.pairs])   # (pairs, T)
        self.first_of = {}                                    # image -> row of its pairs
        for row, (i, _k) in enumerate(self.pairs):
            self.first_of.setdefault(i, row)
        self.count_of = [len(caps) for caps in self.ids]

    def epoch_rows(self, epoch: int) -> torch.Tensor:
        """Rows of ``self.captions`` for this epoch, shuffled; the same epoch gives the same order."""
        g = torch.Generator().manual_seed(self.seed + epoch)
        if self.all_captions:
            rows = torch.arange(len(self.pairs))
        else:   # one random caption per image, like the plain loader
            rows = torch.tensor([self.first_of[i] + int(torch.randint(n, (1,), generator=g))
                                 for i, n in enumerate(self.count_of)])
        return rows[torch.randperm(len(rows), generator=g)]

    def image_of(self, rows: torch.Tensor) -> torch.Tensor:
        return torch.tensor([self.pairs[int(r)][0] for r in rows])


class CachedCaptionBatches:
    def __init__(self, model, loaders: dict, device: torch.device, batch_size: int,
                 all_captions: bool = True, seed: int = 42, num_workers: int = 2, progress: bool = True):
        self.device, self.batch_size = device, batch_size
        train_ds, refs_ds = loaders["train"].dataset, loaders["val_refs"].dataset
        self.train_index = _CaptionIndex(train_ds, all_captions, seed)
        self.val_captions = _pad([caps[0] for caps in refs_ds.ids])     # first caption, as the val loader
        self.val_refs, self.val_names = refs_ds.references, list(refs_ds.file_names)

        self.train_memory = self._encode(model, train_ds, num_workers, progress, "train")
        self.val_memory = self._encode(model, refs_ds, num_workers, progress, "val")
        gb = (self.train_memory.numel() + self.val_memory.numel()) * 2 / 1e9
        print(f"[caption] cached encoder features: train {tuple(self.train_memory.shape)}, "
              f"val {tuple(self.val_memory.shape)} ({gb:.2f} GB fp16 on {self.train_memory.device}); "
              f"{len(self.train_index.pairs) if all_captions else len(train_ds)} training captions per epoch")

    def _encode(self, model, dataset, num_workers: int, progress: bool, name: str) -> torch.Tensor:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers,
                            collate_fn=_images_only, pin_memory=self.device.type == "cuda")
        model.eval()
        chunks = []
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            for images in tqdm(loader, desc=f"caching {name} features", leave=False, disable=not progress):
                chunks.append(model.encode(images.to(self.device, non_blocking=True)).half())
        return torch.cat(chunks)                # stays on the device: no data loading during training

    def train_batches(self, epoch: int):
        rows = self.train_index.epoch_rows(epoch)
        for start in range(0, len(rows), self.batch_size):
            r = rows[start:start + self.batch_size]
            images = self.train_index.image_of(r).to(self.train_memory.device)
            yield self.train_memory[images], _trim(self.train_index.captions[r]).to(self.device)

    def val_batches(self):
        for start in range(0, len(self.val_captions), self.batch_size):
            end = start + self.batch_size
            yield self.val_memory[start:end], _trim(self.val_captions[start:end]).to(self.device)

    def val_ref_batches(self):
        for start in range(0, len(self.val_refs), self.batch_size):
            end = start + self.batch_size
            yield self.val_memory[start:end], self.val_refs[start:end], self.val_names[start:end]

    def num_train_batches(self) -> int:
        n = len(self.train_index.pairs) if self.train_index.all_captions else len(self.train_index.ids)
        return -(-n // self.batch_size)


class OnTheFlyCaptionBatches:
    """Runs the frozen encoder on every batch (needed when training images are augmented)."""

    def __init__(self, model, loaders: dict, device: torch.device):
        self.model, self.loaders, self.device = model, loaders, device

    def _memory(self, images):
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            return self.model.encode(images.to(self.device, non_blocking=True))

    def train_batches(self, epoch: int):
        for images, captions, _ in self.loaders["train"]:
            yield self._memory(images), captions.to(self.device, non_blocking=True)

    def val_batches(self):
        for images, captions, _ in self.loaders["val"]:
            yield self._memory(images), captions.to(self.device, non_blocking=True)

    def val_ref_batches(self):
        for images, refs, names in self.loaders["val_refs"]:
            yield self._memory(images), refs, names

    def num_train_batches(self) -> int:
        return len(self.loaders["train"])


def encode_ref_batches(model, loader, device: torch.device):
    """``(images, refs, names)`` batches of a ``*_refs`` loader -> ``(memory, refs, names)``."""
    for images, refs, names in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            memory = model.encode(images.to(device, non_blocking=True))
        yield memory, refs, names


def build_caption_batches(model, loaders: dict, cfg, device: torch.device):
    """Cached features unless disabled or the training images are augmented."""
    d = cfg.data
    augment = d.get("augment", "none")
    if d.get("cache_features", True) and augment == "none":
        return CachedCaptionBatches(model, loaders, device, d.get("batch_size", 64),
                                    all_captions=bool(d.get("all_captions", True)), seed=cfg.get("seed", 42),
                                    num_workers=d.get("num_workers", 2), progress=cfg.train.get("progress", True))
    if d.get("cache_features", True):
        print(f"[caption] data.augment={augment}: features change every epoch, so they are not cached")
    if d.get("all_captions", True):
        print("[caption] data.all_captions needs cached features; using one random caption per image")
    return OnTheFlyCaptionBatches(model, loaders, device)
