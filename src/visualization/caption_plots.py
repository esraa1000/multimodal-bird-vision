"""Captioning figures: training curves and generated-vs-reference caption examples."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from src.visualization.plots import _save, plt

CURVE_METRICS = [("bleu4", "BLEU-4"), ("rouge_l", "ROUGE-L"), ("cider", "CIDEr-D")]


def plot_caption_curves(history: list[dict], out_path: str | Path) -> Path:
    """Left: train vs. val cross-entropy per word. Right: val caption metrics (greedy)."""
    epochs = [h["epoch"] for h in history]
    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(11, 4))
    for split in ("train", "val"):
        ax_loss.plot(epochs, [h[f"{split}/loss"] for h in history], marker=".", label=split)
    ax_loss.set(title="Loss (teacher forcing)", xlabel="epoch", ylabel="cross-entropy per word")

    for key, label in CURVE_METRICS:
        points = [(h["epoch"], h[f"val/{key}"]) for h in history if f"val/{key}" in h]
        if points:
            ax_metric.plot(*zip(*points), marker=".", label=label)
    ax_metric.set(title="Validation captions (greedy)", xlabel="epoch", ylabel="score")
    for ax in (ax_loss, ax_metric):
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    return _save(fig, out_path)


def plot_caption_examples(images: list[np.ndarray], hypotheses: list[str], references: list[list[str]],
                          scores: list[float], out_path: str | Path, title: str,
                          score_name: str = "CIDEr-D", n_refs: int = 2) -> Path:
    """One panel per image: the photo, the generated caption and ``n_refs`` human captions."""
    n = len(images)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 5.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, hyp, refs, score in zip(axes.flat, images, hypotheses, references, scores):
        ax.imshow(image)
        text = [f"Generated ({score_name} {score:.2f}):", *textwrap.wrap(hyp or "<empty>", 42), ""]
        for k, ref in enumerate(refs[:n_refs], 1):
            text += [f"Reference {k}:", *textwrap.wrap(ref, 42)]
        ax.text(0.0, -0.03, "\n".join(text), transform=ax.transAxes, va="top", ha="left", fontsize=8.5)
    fig.suptitle(title, fontsize=12)
    return _save(fig, out_path, rect=(0, 0, 1, 0.97))


def plot_attention_map(image: np.ndarray, words: list[str], attention: np.ndarray, grid: tuple[int, int],
                       out_path: str | Path, title: str, cols: int = 5) -> Path:
    """One panel per generated word: where the decoder looked when it wrote that word.

    ``attention`` is ``(len(words), h * w)`` (each row sums to 1); each row is reshaped to the
    encoder grid ``(h, w)`` (7x7 EfficientNet-B0, 14x14 scratch CNN), smoothly upsampled to the
    image size and drawn over the image (bright = looked here).
    """
    from PIL import Image as PILImage

    H, W = image.shape[:2]
    panels = ["<image>"] + list(words)
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (ax, word) in enumerate(zip(axes.flat, panels)):
        ax.imshow(image)
        if k == 0:
            ax.set_title("input", fontsize=10)
            continue
        alpha = attention[k - 1].reshape(grid)
        alpha = alpha / max(alpha.max(), 1e-8)
        up = np.asarray(PILImage.fromarray((alpha * 255).astype(np.uint8)).resize((W, H), PILImage.BICUBIC)) / 255.0
        ax.imshow(up, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        ax.set_title(word, fontsize=11)
    fig.suptitle(title, fontsize=11)
    return _save(fig, out_path, rect=(0, 0, 1, 0.95))


def denormalize(images, mean, std) -> list[np.ndarray]:
    """Normalized ``(B, 3, H, W)`` tensor -> list of ``(H, W, 3)`` arrays in [0, 1] for imshow."""
    x = images.detach().float().cpu().numpy()
    x = x * np.asarray(std)[None, :, None, None] + np.asarray(mean)[None, :, None, None]
    return [np.moveaxis(np.clip(im, 0, 1), 0, -1) for im in x]
