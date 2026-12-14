"""Caption preprocessing: splitting, cleaning, tokenizing and the vocabulary."""

import random
from collections import Counter

import pytest
from datasets import Dataset

from src.data.captions import (EOS, PAD, SOS, SPECIALS, UNK, Vocabulary, clean_caption, load_fixes,
                               split_description, tokenize, train_descriptions, typo_candidates)


def test_split_description_gives_ten_captions_and_drops_the_empty_last_piece():
    text = "".join(f"caption number {i}\n" for i in range(10))    # ends with a newline, like the dataset
    assert len(text.split("\n")) == 11
    parts = split_description(text)
    assert len(parts) == 10 and parts[0] == "caption number 0"
    assert split_description("a\n\n  \nb\n") == ["a", "b"]


@pytest.mark.parametrize("raw, expected", [
    ("This Bird HAS a Red Crown.", "this bird has a red crown"),
    ("this��bird��has", "this bird has"),                  # broken characters were spaces
    ("black & white head", "black and white head"),
    ("it's a bird's wing, that's all", "its a birds wing thats all"),         # apostrophes removed
    ("a medium-sized, spotted-white bird", "a medium sized spotted white bird"),
    ("yellow/orange wing;bar (small)", "yellow orange wing bar small"),
    ("two  wing   bars\t2 of them", "two wing bars 2 of them"),               # whitespace collapsed, digits kept
    ("", ""),
])
def test_clean_caption(raw, expected):
    assert clean_caption(raw, fixes={}) == expected


def test_typo_fixes_replace_whole_words_only_and_may_add_words():
    fixes = {"whtie": "white", "witha": "with a"}
    assert clean_caption("a whtie bird witha beak", fixes) == "a white bird with a beak"
    assert clean_caption("whitewash", fixes) == "whitewash"       # no partial matches
    assert tokenize("a whtie bird", fixes) == ["a", "white", "bird"]


def test_load_fixes_reads_wrong_right_columns(tmp_path):
    path = tmp_path / "fixes.csv"
    path.write_text("wrong,right\nwhtie,white\nwitha,with a\n", encoding="utf-8")
    assert load_fixes(path) == {"whtie": "white", "witha": "with a"}


def test_the_project_fixes_file_is_consistent_and_used_by_default():
    fixes = load_fixes()
    assert len(fixes) > 50
    for wrong, right in fixes.items():
        assert wrong.isalnum() and wrong == wrong.lower(), wrong      # same form clean_caption produces
        assert wrong != right
        assert not set(right.split()) & set(fixes), (wrong, right)    # fixes are applied once: no chains
    # bird terms the spell checker would 'correct' wrongly must stay as they are
    for term in ("wingbars", "eyering", "rectrices", "superciliary", "undertail", "tarsus"):
        assert term not in fixes
    assert clean_caption("A whtie Bird, witha retrices & beek.") == "a white bird with a rectrices and beak"


def test_vocabulary_specials_frequency_filter_and_deterministic_order():
    captions = [["a", "red", "bird"], ["a", "red", "wing"], ["a", "blue", "bird"], ["rare"]]
    vocab = Vocabulary.build(captions, min_freq=2)
    assert vocab.itos[:4] == SPECIALS == [PAD, SOS, EOS, UNK]
    assert (vocab.pad_id, vocab.sos_id, vocab.eos_id, vocab.unk_id) == (0, 1, 2, 3)
    assert vocab.itos[4:] == ["a", "bird", "red"]          # most frequent first, ties alphabetical
    assert "rare" not in vocab.stoi and "wing" not in vocab.stoi and len(vocab) == 7
    shuffled = captions[:]
    random.Random(0).shuffle(shuffled)
    assert Vocabulary.build(shuffled, min_freq=2).itos == vocab.itos


def test_encode_adds_sos_eos_marks_unknowns_and_truncates():
    vocab = Vocabulary.build([["a", "red", "bird"]] * 3, min_freq=1, max_len=3)
    ids = vocab.encode(["a", "red", "zebra"])
    assert ids == [vocab.sos_id, vocab.stoi["a"], vocab.stoi["red"], vocab.unk_id, vocab.eos_id]
    long = vocab.encode(["a"] * 10)
    assert len(long) == 3 + 2 and long[-1] == vocab.eos_id        # cut to max_len words, then <eos>


def test_decode_stops_at_eos_and_skips_padding_and_sos():
    vocab = Vocabulary.build([["a", "red", "bird"]] * 3, min_freq=1)
    ids = vocab.encode(["a", "red", "bird"]) + [vocab.pad_id] * 3
    assert vocab.decode(ids) == "a red bird"
    assert vocab.decode([vocab.sos_id, vocab.stoi["a"], vocab.eos_id, vocab.stoi["bird"]]) == "a"


def test_vocabulary_save_and_load_round_trip(tmp_path):
    vocab = Vocabulary.build([["a", "red", "bird"]] * 3, min_freq=2, max_len=20)
    vocab.save(tmp_path / "vocab.json")
    loaded = Vocabulary.load(tmp_path / "vocab.json")
    assert loaded.itos == vocab.itos and loaded.min_freq == 2 and loaded.max_len == 20
    assert loaded.encode(["a", "bird"]) == vocab.encode(["a", "bird"])
    (tmp_path / "bad.json").write_text('{"min_freq": 1, "max_len": 5, "itos": ["x"]}')
    with pytest.raises(ValueError, match="does not start with"):
        Vocabulary.load(tmp_path / "bad.json")


def test_only_listed_images_feed_the_vocabulary():
    """Words that appear only in validation captions must not enter the vocabulary."""
    hf = Dataset.from_dict({"file_name": ["t.jpg", "v.jpg"],
                            "description": ["a red bird\n", "a zebra bird\n"]})
    train_text = train_descriptions(hf, ["t.jpg"])
    assert train_text == ["a red bird\n"]
    vocab = Vocabulary.build([tokenize(c, {}) for d in train_text for c in split_description(d)], min_freq=1)
    assert "zebra" not in vocab.stoi and vocab.encode(["zebra"])[1] == vocab.unk_id


def test_typo_candidates_flag_unknown_frequent_words_with_a_suggestion():
    counts = Counter({"bird": 50, "whtie": 5, "rarer": 1, "orage": 1})
    rows = typo_candidates(counts, min_freq=3)
    assert [r[0] for r in rows] == ["whtie"] and rows[0][1] == 5 and rows[0][2] == "white"
