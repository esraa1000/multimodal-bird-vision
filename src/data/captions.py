"""Caption preprocessing: split, clean, tokenize and build the vocabulary.

Each CUB record has one ``description`` string holding ten captions, one per line (the
string ends with a newline, so a plain split gives an 11th, empty piece). Steps:

1. ``split_description``: the ten captions of one image.
2. ``clean_caption``: lowercase, repair broken characters, remove punctuation, collapse
   whitespace, apply the reviewed typo fixes (``configs/data/caption_fixes.csv``).
3. ``tokenize``: the cleaned caption split into words.
4. ``Vocabulary``: word <-> integer id, with the special tokens ``<pad> <sos> <eos> <unk>``.

The vocabulary is built from the training split only (``configs/data/split_seed42.json``),
never from validation or test captions.

    python -m src.data.captions                              # build configs/data/vocab.json
    python -m src.data.captions --typo-candidates out.csv    # list words to review for typos

Use ``clean_caption`` on any other text that is compared with the references (for example
captions written by another model), so both sides are cleaned the same way.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

from src.config import load_config
from src.data.download import load_cub
from src.utils.paths import PROJECT_ROOT, get_data_dir, resolve_path

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]            # ids 0, 1, 2, 3 in every vocabulary

DEFAULT_MIN_FREQ = 3    # words seen fewer times in the training captions become <unk>
DEFAULT_MAX_LEN = 32    # words kept per caption (99% of training captions are this short)

FIXES_FILE = PROJECT_ROOT / "configs" / "data" / "caption_fixes.csv"
VOCAB_FILE = PROJECT_ROOT / "configs" / "data" / "vocab.json"


# ----------------------------------------------------------------- splitting and cleaning

def split_description(description: str) -> list[str]:
    """One description string -> its captions (empty pieces dropped, so 10 per image)."""
    return [caption for caption in description.split("\n") if caption.strip()]


def load_fixes(path: str | Path = FIXES_FILE) -> dict[str, str]:
    """Typo fixes from a CSV with the columns ``wrong,right`` (``right`` may be several words)."""
    with open(path, newline="", encoding="utf-8") as f:
        return {row["wrong"]: row["right"] for row in csv.DictReader(f)}


@lru_cache(maxsize=1)
def _default_fixes() -> dict[str, str]:
    return load_fixes()


def clean_caption(text: str, fixes: dict[str, str] | None = None) -> str:
    """Raw caption -> cleaned caption (lowercase words separated by single spaces).

    ``fixes`` maps a wrong word to its replacement; ``None`` uses the project's
    ``configs/data/caption_fixes.csv`` and ``{}`` applies no fixes.
    """
    if fixes is None:
        fixes = _default_fixes()
    text = text.replace("�", " ").lower()       # a broken character stands where a space was
    text = text.replace("&", " and ").replace("'", "")   # "it's" -> "its"
    text = re.sub(r"[^a-z0-9]+", " ", text)          # hyphens, slashes, commas, ... -> one space
    words: list[str] = []
    for word in text.split():
        words.extend(fixes.get(word, word).split())
    return " ".join(words)


def tokenize(text: str, fixes: dict[str, str] | None = None) -> list[str]:
    """Raw caption -> list of cleaned words."""
    return clean_caption(text, fixes).split()


# ------------------------------------------------------------------------- vocabulary

class Vocabulary:
    """Word <-> id table. Ids 0-3 are ``<pad> <sos> <eos> <unk>``; words follow by frequency."""

    def __init__(self, words: list[str], min_freq: int = DEFAULT_MIN_FREQ,
                 max_len: int = DEFAULT_MAX_LEN):
        self.itos = SPECIALS + list(words)
        self.stoi = {word: i for i, word in enumerate(self.itos)}
        self.min_freq = min_freq
        self.max_len = max_len

    pad_id, sos_id, eos_id, unk_id = 0, 1, 2, 3

    @classmethod
    def build(cls, token_lists: Iterable[list[str]], min_freq: int = DEFAULT_MIN_FREQ,
              max_len: int = DEFAULT_MAX_LEN) -> "Vocabulary":
        """Keep the words seen at least ``min_freq`` times. Most frequent first, ties in
        alphabetical order, so the same captions always give the same ids."""
        counts = Counter(word for tokens in token_lists for word in tokens)
        words = sorted((w for w, c in counts.items() if c >= min_freq and w not in SPECIALS),
                       key=lambda w: (-counts[w], w))
        return cls(words, min_freq, max_len)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        """Words -> ``[<sos>, id, id, ..., <eos>]``; unknown words become ``<unk>`` and
        anything beyond ``max_len`` words is cut off."""
        ids = [self.stoi.get(word, self.unk_id) for word in tokens[: self.max_len]]
        return [self.sos_id] + ids + [self.eos_id]

    def decode(self, ids: Iterable[int]) -> str:
        """Ids -> text. Stops at ``<eos>`` and leaves out ``<pad>`` and ``<sos>``."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i not in (self.pad_id, self.sos_id):
                words.append(self.itos[i])
        return " ".join(words)

    def save(self, path: str | Path = VOCAB_FILE) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"min_freq": self.min_freq, "max_len": self.max_len, "itos": self.itos},
                      f, indent=1)

    @classmethod
    def load(cls, path: str | Path = VOCAB_FILE) -> "Vocabulary":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data["itos"][: len(SPECIALS)] != SPECIALS:
            raise ValueError(f"{path} does not start with {SPECIALS}")
        return cls(data["itos"][len(SPECIALS):], data["min_freq"], data["max_len"])


# ------------------------------------------------------------- building from the dataset

def train_descriptions(hf_dataset, file_names: list[str]) -> list[str]:
    """The ``description`` of each listed image, in the listed order."""
    row_of = {name: row for row, name in enumerate(hf_dataset["file_name"])}
    descriptions = hf_dataset["description"]
    return [descriptions[row_of[name]] for name in file_names]


def typo_candidates(word_counts: Counter, min_freq: int) -> list[tuple[str, int, str]]:
    """Words a spell checker does not know, seen at least ``min_freq`` times: ``(word, count,
    suggestion)``. The suggestion is only a hint; bird terms such as ``wingbars`` are
    flagged and the checker would 'correct' them wrongly, so a person reviews the list."""
    from spellchecker import SpellChecker

    checker = SpellChecker()
    flagged = checker.unknown(list(word_counts))
    rows = [(w, word_counts[w], checker.correction(w) or "") for w in flagged
            if word_counts[w] >= min_freq]
    return sorted(rows, key=lambda r: (-r[1], r[0]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the caption vocabulary from the train split.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--min-freq", type=int, default=DEFAULT_MIN_FREQ)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--out", default=str(VOCAB_FILE), help="where to write the vocabulary")
    parser.add_argument("--typo-candidates", help="write words to review for typos to this CSV and stop")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    with open(resolve_path(cfg.data.get("split_file", "configs/data/split_seed42.json")),
              encoding="utf-8") as f:
        split = json.load(f)
    train_hf = load_cub(get_data_dir(cfg.get("paths", {})), "train")
    captions = [c for d in train_descriptions(train_hf, split["train"]) for c in split_description(d)]

    if args.typo_candidates:
        counts = Counter(w for c in captions for w in tokenize(c, fixes={}))
        rows = typo_candidates(counts, args.min_freq)
        with open(args.typo_candidates, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["word", "count", "suggestion"])
            writer.writerows(rows)
        print(f"{len(rows)} candidate words (seen at least {args.min_freq} times) -> {args.typo_candidates}")
        return

    if FIXES_FILE.exists():
        fixes = load_fixes()
    else:
        fixes = {}
        print(f"[captions] WARNING: {FIXES_FILE} not found; building without typo fixes")
    token_lists = [tokenize(c, fixes) for c in captions]
    vocab = Vocabulary.build(token_lists, args.min_freq, args.max_len)
    vocab.save(args.out)

    lengths = np.array([len(t) for t in token_lists])
    ids = [i for t in token_lists for i in vocab.encode(t)[1:-1]]
    print(f"[captions] {len(captions)} train captions from {len(split['train'])} images, {len(fixes)} typo fixes")
    print(f"[captions] words per caption: mean {lengths.mean():.1f}, median {np.median(lengths):.0f}, "
          f"99th percentile {np.percentile(lengths, 99):.0f}, max {lengths.max()}; "
          f"longer than {args.max_len}: {(lengths > args.max_len).mean() * 100:.2f}%")
    print(f"[captions] vocabulary: {len(vocab)} ids (4 special + {len(vocab) - 4} words, min_freq {args.min_freq}); "
          f"<unk> share of train tokens: {np.mean([i == vocab.unk_id for i in ids]) * 100:.2f}%")
    print(f"[captions] saved {args.out}")


if __name__ == "__main__":
    main()
