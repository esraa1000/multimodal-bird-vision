"""Tests for the caption comparison script (small made-up run folders, no data or GPU)."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_captioning", ROOT / "scripts" / "compare_captioning.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

# A different value for every split and metric, so swapped columns are noticed.
SCORES = {split: {m: base + i / 100 for i, m in enumerate(compare.METRICS)}
          for split, base in (("val", 0.1), ("test", 0.5))}


def make_evaluation(outputs: Path, name: str, split: str, run: str, stamp: str = "000001",
                    files=("a.jpg", "b.jpg"), **changed) -> None:
    folder = outputs / f"{name}_eval-{split}_20260101-{stamp}"
    folder.mkdir()
    metrics = {**SCORES[split], "distinct_words": 3, "beam_size": 3, "length_penalty": 0.7,
               "checkpoint": f"outputs\\{run}\\best.pt", **changed}
    (folder / "metrics.json").write_text(json.dumps(metrics))
    with open(folder / "captions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "generated"])
        writer.writerows([[file, "a red bird"] for file in files])


def make_run(outputs: Path, name: str, stamp: str = "000000") -> str:
    run = outputs / f"{name}_20260101-{stamp}"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({
        "epochs_trained": 3, "best/epoch": 2, "model/trainable_params": 4_000_000, "time/train_s": 120}))
    return run.name


def make_model(outputs: Path, name: str, **test_changes) -> None:
    run = make_run(outputs, name)
    make_evaluation(outputs, name, "val", run)
    make_evaluation(outputs, name, "test", run, **test_changes)


def test_collect_puts_every_score_in_its_own_column(tmp_path):
    make_model(tmp_path, "caption_lstm")
    make_model(tmp_path, "caption_lstm_scratch")
    rows, captions, _ = compare.collect(tmp_path, ["caption_lstm", "caption_lstm_scratch"])
    assert [r["encoder"] for r in rows] == ["EfficientNet-B0", "Scratch CNN"]
    for split in ("val", "test"):
        for metric in compare.METRICS:
            assert rows[0][f"{split}_{metric}"] == pytest.approx(SCORES[split][metric])
    assert rows[0]["distinct_captions"] == 1 and rows[0]["train_minutes"] == 2.0
    assert len(captions["caption_lstm"]) == 2


def test_collect_uses_the_newest_folders(tmp_path):
    make_model(tmp_path, "caption_lstm")
    newer = make_run(tmp_path, "caption_lstm", stamp="000002")
    make_evaluation(tmp_path, "caption_lstm", "val", newer, stamp="000003")
    make_evaluation(tmp_path, "caption_lstm", "test", newer, stamp="000003")
    _, _, folders = compare.collect(tmp_path, ["caption_lstm"])
    assert [f.name[-6:] for f in folders["caption_lstm"]] == ["000002", "000003", "000003"]


@pytest.mark.parametrize("changed", [{"files": ("a.jpg", "c.jpg")}, {"beam_size": 1}, {"length_penalty": 0.0}])
def test_collect_rejects_models_scored_differently(tmp_path, changed):
    make_model(tmp_path, "caption_lstm")
    make_model(tmp_path, "caption_transformer", **changed)
    with pytest.raises(ValueError, match="other images or decoding settings"):
        compare.collect(tmp_path, ["caption_lstm", "caption_transformer"])


@pytest.mark.parametrize("checkpoint", ["outputs/another_run/best.pt",
                                        "outputs/caption_lstm_20260101-000000/last.pt"])
def test_collect_rejects_test_scores_of_another_checkpoint(tmp_path, checkpoint):
    make_model(tmp_path, "caption_lstm", checkpoint=checkpoint)
    with pytest.raises(ValueError, match="not the run"):
        compare.collect(tmp_path, ["caption_lstm"])


def test_model_is_selected_on_validation_not_test():
    rows = [{"model": "a", "val_cider": 0.9, "test_cider": 0.1},
            {"model": "b", "val_cider": 0.2, "test_cider": 0.8}]
    assert compare.select_model(rows) == "a"


def test_same_caption_row_takes_the_sentence_from_training_only():
    train = ["a red bird", "a red bird", "blue wings"]
    test_references = [["blue wings"], ["blue wings"]]
    sentence, row = compare.constant_caption_row(train, test_references)
    assert sentence == "a red bird"
    assert row["test_bleu1"] == 0.0 and row["distinct_captions"] == 1
