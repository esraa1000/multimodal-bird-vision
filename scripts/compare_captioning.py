"""Put the caption models side by side: one table, one chart and the same birds for every model.

    python scripts/compare_captioning.py

Reads the newest training run and the newest validation and test evaluations of each config in
``outputs/`` and writes ``reports/captioning/``. It also copies each run's evidence (config,
logs, curves, scores, test captions) and the SHA-256 of its ``best.pt`` into that folder.
Nothing is trained or decoded here.

The last table row is a reference point, not a model: every image gets the same sentence (the
most frequent training caption). It shows how much of a score comes from the dataset's
repetitive wording alone.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import textwrap
from collections import Counter
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.caption_metrics import caption_metrics  # noqa: E402
from src.visualization.plots import _save, plt  # noqa: E402

# config name -> (encoder, decoder)
MODELS = {
    "caption_lstm": ("EfficientNet-B0", "LSTM"),
    "caption_lstm_attention": ("EfficientNet-B0", "LSTM + attention"),
    "caption_transformer": ("EfficientNet-B0", "Transformer"),
    "caption_lstm_scratch": ("Scratch CNN", "LSTM"),
    "caption_lstm_attention_scratch": ("Scratch CNN", "LSTM + attention"),
    "caption_transformer_scratch": ("Scratch CNN", "Transformer"),
}
EXAMPLES = 6      # birds in the side-by-side figure
METRICS = ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider"]
RUN_FILES = ["config.yaml", "summary.json", "metrics.jsonl", "training_curves.png"]
TEST_FILES = ["metrics.json", "captions.csv"]
SELECTED_FILES = ["examples_best.png", "examples_worst.png"]   # large: selected model only


def latest(root: Path, pattern: str) -> Path:
    """Newest match by name: every folder name ends in ``YYYYMMDD-HHMMSS``."""
    found = list(root.glob(pattern))
    if not found:
        raise FileNotFoundError(f"No folder matches {root / pattern}")
    return max(found, key=lambda p: p.name)


def read_captions(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect(outputs: Path, names) -> tuple[list[dict], dict, dict]:
    """``(table rows, {name: test captions}, {name: (run, val, test) folders})``.

    Raises unless every score belongs to that run's ``best.pt`` and all models were scored on the
    same images with the same decoding settings.
    """
    rows, captions, folders = [], {}, {}
    expected = {}    # split -> (beam, length penalty, image names) of the first model
    for name in names:
        run = latest(outputs, f"{name}_2*")          # training runs end in a timestamp
        val = latest(outputs, f"{name}_eval-val_*")
        test = latest(outputs, f"{name}_eval-test_*")
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        scores = {}
        for split, folder in (("val", val), ("test", test)):
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            # PureWindowsPath splits on both "\\" and "/", so Windows results also read on Linux.
            checkpoint = PureWindowsPath(metrics["checkpoint"])
            if (checkpoint.parent.name, checkpoint.name) != (run.name, "best.pt"):
                raise ValueError(f"{folder.name} scored {metrics['checkpoint']}, not the run {run.name}'s best.pt")
            table = read_captions(folder / "captions.csv")
            settings = (metrics["beam_size"], metrics["length_penalty"], [r["file_name"] for r in table])
            if expected.setdefault(split, settings) != settings:
                raise ValueError(f"{folder.name} used other images or decoding settings than the other models")
            scores[split] = metrics
            if split == "test":
                captions[name] = table

        encoder, decoder = MODELS[name]
        rows.append({
            "model": name, "encoder": encoder, "decoder": decoder,
            **{f"val_{m}": round(scores["val"][m], 4) for m in METRICS},
            **{f"test_{m}": round(scores["test"][m], 4) for m in METRICS},
            "distinct_captions": len({row["generated"] for row in captions[name]}),
            "distinct_words": scores["test"]["distinct_words"],
            "epochs": summary["epochs_trained"], "best_epoch": summary["best/epoch"],
            "trainable_params_m": round(summary["model/trainable_params"] / 1e6, 2),
            "train_minutes": round(summary["time/train_s"] / 60, 1),
        })
        folders[name] = (run, val, test)
    return rows, captions, folders


def select_model(rows: list[dict]) -> str:
    """The model is chosen on validation CIDEr-D, never on test."""
    return max(rows, key=lambda r: r["val_cider"])["model"]


def constant_caption_row(train_captions: list[str], references: list[list[str]]) -> tuple[str, dict]:
    """Score one fixed sentence (the most frequent training caption) on every test image."""
    sentence = Counter(train_captions).most_common(1)[0][0]
    scores = caption_metrics([sentence] * len(references), references)
    row = {"model": "same caption for every image", "encoder": "-", "decoder": "-",
           **{f"test_{m}": round(scores[m], 4) for m in METRICS},
           "distinct_captions": 1, "distinct_words": scores["distinct_words"]}
    return sentence, row


def write_table(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot_scores(rows: list[dict], path: Path) -> Path:
    labels = [f"{r['decoder']}\n{r['encoder']}" if r["encoder"] != "-" else "same caption\nfor every image"
              for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, title in zip(axes, ("test_cider", "test_bleu4"), ("CIDEr-D (test)", "BLEU-4 (test)")):
        bars = ax.barh(labels, [r[key] for r in rows])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.margins(x=0.12)
    return _save(fig, path)


def plot_same_images(images, names, references, captions: dict, path: Path) -> Path:
    """One row per bird: the photo, one human caption and every model's caption."""
    by_name = {model: {r["file_name"]: r["generated"] for r in rows} for model, rows in captions.items()}
    fig, axes = plt.subplots(len(images), 2, figsize=(13, 3.1 * len(images)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 2.6]})
    for (ax_image, ax_text), image, name, refs in zip(axes, images, names, references):
        ax_image.imshow(image)
        ax_image.axis("off")
        ax_text.axis("off")
        lines = textwrap.wrap(f"Human: {refs[0]}", 95)
        for model in captions:
            encoder, decoder = MODELS[model]
            lines += textwrap.wrap(f"{decoder}, {encoder}: {by_name[model][name]}", 95)
        ax_text.text(0, 0.5, "\n".join(lines), va="center", ha="left", fontsize=9)
    return _save(fig, path)


def copy_evidence(folders: dict, selected: str, report: Path) -> None:
    """Each model's files and checkpoint hash; the large example figures for the selected model only."""
    checksums = []
    for name, (run, val, test) in folders.items():
        target = report / name
        shutil.rmtree(target, ignore_errors=True)    # no stale files from an earlier selection
        target.mkdir(parents=True)
        for folder, files in ((run, RUN_FILES), (test, TEST_FILES + (SELECTED_FILES if name == selected else []))):
            for file in files:
                shutil.copy2(folder / file, target / file)
        shutil.copy2(val / "metrics.json", target / "metrics_val.json")
        with open(run / "best.pt", "rb") as f:
            checksums.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {name}/best.pt  ({run.name})")
    (report / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")


def main() -> None:
    from src.config import load_config
    from src.data import build_caption_dataloaders
    from src.data.caption_dataset import collate_references
    from src.data.transforms import get_mean_std
    from src.visualization.caption_plots import denormalize

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "captioning")
    args = parser.parse_args()

    rows, captions, folders = collect(args.outputs, list(MODELS))
    selected = select_model(rows)

    cfg = load_config(ROOT / "configs" / "caption_base.yaml", ["tracker.name=local"])
    loaders = build_caption_dataloaders(cfg)
    train, test = loaders["train"].dataset, loaders["test_refs"].dataset
    if [row["file_name"] for row in captions[selected]] != test.file_names:
        raise ValueError("The test evaluations do not cover the whole test set")
    sentence, baseline = constant_caption_row([c for refs in train.references for c in refs], test.references)
    rows.append(baseline)

    write_table(rows, args.report / "comparison.csv")
    plot_scores(rows, args.report / "comparison.png")

    # Evenly spaced through the test set (ordered by species), so no hand-picking.
    step = len(test) // EXAMPLES
    images, references, names = collate_references([test[step // 2 + k * step] for k in range(EXAMPLES)])
    mean, std = get_mean_std(cfg.data.get("normalize"))
    plot_same_images(denormalize(images, mean, std), names, references, captions, args.report / "same_images.png")
    copy_evidence(folders, selected, args.report)

    print(f"Same-caption sentence: {sentence!r}")
    for row in rows:
        print(f"{row['model']:32s} test CIDEr {row['test_cider']:.4f} BLEU-4 {row['test_bleu4']:.4f} "
              f"ROUGE-L {row['test_rouge_l']:.4f}")
    print(f"Selected on validation CIDEr-D: {selected}")
    print(f"Report written to {args.report}")


if __name__ == "__main__":
    main()
