"""Caption data: each bird image with its captions as vocabulary ids (or as text).

    from src.data.caption_dataset import build_caption_dataloaders
    loaders = build_caption_dataloaders(cfg)
    images, captions, lengths = next(iter(loaders["train"]))   # (B,3,H,W), (B,T) long, (B,) long
    images, refs, names = next(iter(loaders["val_refs"]))      # (B,3,H,W), B lists of 10 strings, B file names

Loaders returned:

* ``train``: one *random* caption per image, a different one every epoch, shuffled.
* ``val``: the *first* caption of each image (always the same), to measure a validation loss.
* ``val_refs`` / ``test_refs``: all ten cleaned reference captions of each image as text,
  for BLEU, ROUGE-L and figures. They are not cut to the maximum length.

A caption becomes ``[<sos>, word ids..., <eos>]``; captions in a batch are padded on the right
with ``<pad>`` to the longest one, and ``lengths`` counts ``<sos>`` and ``<eos>``. For teacher
forcing, feed ``captions[:, :-1]`` and predict ``captions[:, 1:]``.

Config keys (``data`` section): split_file, img_size, batch_size, num_workers, augment
(none | light | strong, training only), normalize (match the encoder: imagenet for the pretrained
encoder, dataset for the one trained from scratch), vocab_file; plus ``seed`` and ``paths.*``.
"""

from __future__ import annotations

import json
from functools import partial
from typing import Callable

import torch
from torch.utils.data import DataLoader

from src.data.captions import VOCAB_FILE, Vocabulary, clean_caption, split_description
from src.data.dataset import CUBDataset
from src.data.download import load_cub
from src.data.transforms import build_transforms
from src.registry import DATASETS
from src.utils.paths import get_data_dir, resolve_path
from src.utils.seed import seed_worker

SAMPLE_MODES = ("random", "first", "all")


@DATASETS.register("cub_caption")
class CUBCaptionDataset(CUBDataset):
    """One item per image. What an item holds depends on ``sample``:

    * ``"random"``: ``(image, ids)``, a random one of the image's captions each time it is read.
    * ``"first"``: ``(image, ids)``, always the first caption.
    * ``"all"``: ``(image, references, file_name)``, the ten cleaned captions as text.

    ``image`` is ``(3, H, W)`` and ``ids`` a 1-D long tensor ``[<sos>, ..., <eos>]``. Other
    arguments are those of :class:`CUBDataset`; ``vocab`` is a :class:`Vocabulary` and ``fixes``
    the typo fixes for ``clean_caption`` (``None`` = the project's list).
    """

    def __init__(self, hf_dataset, file_names: list[str] | None = None,
                 transform: Callable | None = None, vocab: Vocabulary | None = None,
                 sample: str = "random", fixes: dict[str, str] | None = None):
        if sample not in SAMPLE_MODES:
            raise ValueError(f"Unknown sample '{sample}'. Use one of {SAMPLE_MODES}.")
        if vocab is None:
            raise ValueError("A Vocabulary is required")
        super().__init__(hf_dataset, file_names, transform)
        self.vocab, self.sample = vocab, sample

        # Clean and encode every caption once, here, instead of on every read.
        descriptions = hf_dataset["description"]
        self.references: list[list[str]] = []
        self.ids: list[list[list[int]]] = []
        for name, row in zip(self.file_names, self.rows):
            captions = [clean_caption(c, fixes) for c in split_description(descriptions[row])]
            if not captions:
                raise ValueError(f"{name} has no captions")
            self.references.append(captions)
            self.ids.append([vocab.encode(c.split()) for c in captions])

    def __getitem__(self, i: int):
        image, _label = super().__getitem__(i)
        if self.sample == "all":
            return image, self.references[i], self.file_names[i]
        candidates = self.ids[i]
        k = 0 if self.sample == "first" else int(torch.randint(len(candidates), (1,)))
        return image, torch.tensor(candidates[k], dtype=torch.long)


def collate_captions(batch: list, pad_id: int = 0):
    """``[(image, ids), ...]`` -> ``images (B,3,H,W)``, ``captions (B,T)`` long, ``lengths (B,)`` long.

    ``T`` is the longest caption in this batch; shorter ones are filled with ``pad_id``.
    """
    images = torch.stack([image for image, _ in batch])
    lengths = torch.tensor([len(ids) for _, ids in batch], dtype=torch.long)
    captions = torch.full((len(batch), int(lengths.max())), pad_id, dtype=torch.long)
    for row, (_, ids) in enumerate(batch):
        captions[row, : len(ids)] = ids
    return images, captions, lengths


def collate_references(batch: list):
    """``[(image, refs, name), ...]`` -> ``images (B,3,H,W)``, a list of B reference lists, B names."""
    images = torch.stack([image for image, _, _ in batch])
    return images, [refs for _, refs, _ in batch], [name for _, _, name in batch]


def build_caption_dataloaders(cfg) -> dict[str, DataLoader]:
    """``{"train", "val", "val_refs", "test_refs"}``; same splits as classification."""
    d = cfg.data
    with open(resolve_path(d.get("split_file", "configs/data/split_seed42.json")), encoding="utf-8") as f:
        split = json.load(f)
    vocab = Vocabulary.load(resolve_path(d.get("vocab_file", VOCAB_FILE)))

    img_size = d.get("img_size", 224)
    normalize = d.get("normalize", "dataset")
    train_tf = build_transforms(True, img_size, d.get("augment", "none"), normalize)
    eval_tf = build_transforms(False, img_size, "none", normalize)

    data_dir = get_data_dir(cfg.get("paths", {}))
    train_hf = load_cub(data_dir, "train")
    test_hf = load_cub(data_dir, "test")

    # name -> (dataset, shuffle, collate function)
    pad = partial(collate_captions, pad_id=vocab.pad_id)
    datasets = {
        "train": (CUBCaptionDataset(train_hf, split["train"], train_tf, vocab, "random"), True, pad),
        "val": (CUBCaptionDataset(train_hf, split["val"], eval_tf, vocab, "first"), False, pad),
        "val_refs": (CUBCaptionDataset(train_hf, split["val"], eval_tf, vocab, "all"), False, collate_references),
        "test_refs": (CUBCaptionDataset(test_hf, None, eval_tf, vocab, "all"), False, collate_references),
    }

    generator = torch.Generator().manual_seed(cfg.get("seed", 42))
    return {
        name: DataLoader(
            ds,
            batch_size=d.get("batch_size", 64),
            shuffle=shuffle,
            num_workers=d.get("num_workers", 2),
            worker_init_fn=seed_worker,
            generator=generator,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate,
        )
        for name, (ds, shuffle, collate) in datasets.items()
    }
