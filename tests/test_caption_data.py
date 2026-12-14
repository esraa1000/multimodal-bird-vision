"""Caption dataset, padding and loaders."""

import pytest
import torch

from src.config import load_config
from src.data.caption_dataset import (CUBCaptionDataset, build_caption_dataloaders, collate_captions,
                                      collate_references)
from src.data.captions import Vocabulary, split_description, tokenize
from src.data.download import load_cub
from src.data.transforms import build_transforms
from src.utils.paths import PROJECT_ROOT

COLOURS = ["red", "blue", "green", "black"]


def descriptions_for(names):
    """Ten different captions per image, one per line, ending with a newline like the real data."""
    out = []
    for n, name in enumerate(names):
        colour = COLOURS[n % len(COLOURS)]
        lines = [f"This {colour} bird has wing number {k}, and a {'long ' * k}beak." for k in range(10)]
        out.append("\n".join(lines) + "\n")
    return out


@pytest.fixture
def caption_cub(fake_cub, tmp_path):
    """The fake CUB plus a ``description`` column, and a vocabulary built from its train captions."""
    root = tmp_path / "caption_data"
    for split in ("train", "test"):
        ds = load_cub(fake_cub.root / "data", split)
        ds = ds.add_column("description", descriptions_for(ds["file_name"]))
        ds.save_to_disk(str(root / "cub" / split))
    train = load_cub(root, "train")
    tokens = [tokenize(c) for d in train["description"] for c in split_description(d)]
    vocab = Vocabulary.build(tokens, min_freq=1, max_len=12)
    vocab.save(tmp_path / "vocab.json")
    overrides = fake_cub.overrides + [f"paths.data_dir={root.as_posix()}",
                                      f"data.vocab_file={(tmp_path / 'vocab.json').as_posix()}",
                                      "data.normalize=imagenet"]
    return type("CaptionCub", (), {"root": root, "vocab": vocab, "overrides": overrides})


def make_dataset(caption_cub, sample="random"):
    hf = load_cub(caption_cub.root, "train")
    tf = build_transforms(False, 32, "none", "imagenet")
    return CUBCaptionDataset(hf, None, tf, caption_cub.vocab, sample)


def test_each_image_has_ten_encoded_captions_that_start_and_end_correctly(caption_cub):
    ds = make_dataset(caption_cub)
    vocab = caption_cub.vocab
    assert len(ds) == 24 and all(len(refs) == 10 for refs in ds.references)
    for ids_list in ds.ids:
        assert len(ids_list) == 10
        for ids in ids_list:
            assert ids[0] == vocab.sos_id and ids[-1] == vocab.eos_id
            assert len(ids) <= vocab.max_len + 2
    # decoding the ids gives back the cleaned caption
    assert vocab.decode(ds.ids[0][1]) == ds.references[0][1]


def test_a_random_item_is_an_image_and_a_long_tensor_of_ids(caption_cub):
    image, ids = make_dataset(caption_cub)[0]
    assert image.shape == (3, 32, 32)
    assert ids.dtype == torch.long and ids.ndim == 1 and ids[0] == caption_cub.vocab.sos_id


def test_random_mode_changes_between_reads_but_repeats_with_the_same_seed(caption_cub):
    ds = make_dataset(caption_cub)
    torch.manual_seed(0)
    first_run = [ds[0][1].tolist() for _ in range(30)]
    assert len({tuple(ids) for ids in first_run}) > 1            # several different captions were picked
    torch.manual_seed(0)
    assert [ds[0][1].tolist() for _ in range(30)] == first_run   # reproducible


def test_first_mode_is_always_the_same_caption(caption_cub):
    ds = make_dataset(caption_cub, "first")
    assert all(ds[3][1].tolist() == ds.ids[3][0] for _ in range(5))


def test_all_mode_returns_the_ten_cleaned_references_and_the_file_name(caption_cub):
    ds = make_dataset(caption_cub, "all")
    image, refs, name = ds[2]
    assert image.shape == (3, 32, 32) and len(refs) == 10 and name == ds.file_names[2]
    assert refs[1] == "this green bird has wing number 1 and a long beak"


def test_references_are_not_cut_but_ids_are(caption_cub):
    short = Vocabulary.build([tokenize(c) for r in make_dataset(caption_cub).references for c in r],
                             min_freq=1, max_len=3)
    hf = load_cub(caption_cub.root, "train")
    ds = CUBCaptionDataset(hf, None, build_transforms(False, 32, "none", "imagenet"), short, "all")
    assert len(ds.references[0][9].split()) > 3 and len(ds.ids[0][9]) == 3 + 2


def test_words_missing_from_the_vocabulary_become_unk(caption_cub):
    tiny = Vocabulary.build([["this", "bird"]], min_freq=1)
    hf = load_cub(caption_cub.root, "train")
    ds = CUBCaptionDataset(hf, None, build_transforms(False, 32, "none", "imagenet"), tiny, "first")
    assert tiny.unk_id in ds[0][1].tolist()


def test_invalid_arguments_and_an_image_without_captions_are_rejected(caption_cub):
    hf = load_cub(caption_cub.root, "train")
    with pytest.raises(ValueError, match="Unknown sample"):
        CUBCaptionDataset(hf, None, None, caption_cub.vocab, "some")
    with pytest.raises(ValueError, match="Vocabulary"):
        CUBCaptionDataset(hf, None, None, None)
    blank = hf.select([0]).map(lambda record: {"description": "\n"})    # a record with no caption at all
    with pytest.raises(ValueError, match="no captions"):
        CUBCaptionDataset(blank, None, None, caption_cub.vocab)


def test_collate_captions_pads_on_the_right_and_reports_true_lengths():
    image = torch.zeros(3, 4, 4)
    batch = [(image, torch.tensor([1, 5, 6, 2])), (image, torch.tensor([1, 7, 2])),
             (image, torch.tensor([1, 5, 6, 8, 9, 2]))]
    images, captions, lengths = collate_captions(batch, pad_id=0)
    assert images.shape == (3, 3, 4, 4) and captions.shape == (3, 6) and captions.dtype == torch.long
    assert lengths.tolist() == [4, 3, 6]
    assert captions[1].tolist() == [1, 7, 2, 0, 0, 0]
    assert captions[2].tolist() == [1, 5, 6, 8, 9, 2]
    assert collate_captions(batch, pad_id=9)[1][1].tolist() == [1, 7, 2, 9, 9, 9]


def test_collate_references_keeps_text_and_names():
    image = torch.zeros(3, 4, 4)
    images, refs, names = collate_references([(image, ["a b"] * 10, "x.jpg"), (image, ["c"] * 10, "y.jpg")])
    assert images.shape == (2, 3, 4, 4) and names == ["x.jpg", "y.jpg"]
    assert refs[0][0] == "a b" and len(refs) == 2


def test_loaders_have_the_documented_batches_and_disjoint_splits(caption_cub):
    cfg = load_config(PROJECT_ROOT / "configs" / "base.yaml", caption_cub.overrides)
    loaders = build_caption_dataloaders(cfg)
    assert set(loaders) == {"train", "val", "val_refs", "test_refs"}
    assert {k: len(v.dataset) for k, v in loaders.items()} == {"train": 16, "val": 8, "val_refs": 8, "test_refs": 12}
    assert not set(loaders["train"].dataset.file_names) & set(loaders["val"].dataset.file_names)

    images, captions, lengths = next(iter(loaders["train"]))
    assert images.shape == (4, 3, 32, 32) and captions.shape[0] == 4 and lengths.shape == (4,)
    assert captions.shape[1] == lengths.max() and captions[:, 0].eq(caption_cub.vocab.sos_id).all()
    assert (captions == caption_cub.vocab.pad_id).sum() == (lengths.max() - lengths).sum()   # padding only after <eos>

    images, refs, names = next(iter(loaders["val_refs"]))
    assert len(refs) == len(names) == 4 and all(len(r) == 10 for r in refs)

    first = [c.tolist() for _, c, _ in loaders["val"]]
    assert first == [c.tolist() for _, c, _ in loaders["val"]]     # the validation loader never varies
