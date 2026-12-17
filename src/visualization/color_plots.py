"""Save colorization triplets and training curves."""

from src.visualization.plots import _save, plt


def plot_color_examples(examples, path, title):
    fig, axes = plt.subplots(len(examples), 3, squeeze=False, figsize=(8, 2.6 * len(examples)))
    for ax, label in zip(axes[0], ("Grayscale", "Prediction", "Ground truth")):
        ax.set_title(label)
    for row, (gray, predicted, target, psnr) in zip(axes, examples):
        for ax, image in zip(row, (gray, predicted, target)):
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
        row[1].set_xlabel(f"{psnr:.2f} dB")
    fig.suptitle(title)
    return _save(fig, path, rect=(0, 0, 1, 0.96))


def plot_color_curves(history, path):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for split in ("train", "val"):
        axes[0].plot(epochs, [row[f"{split}/loss"] for row in history], label=f"{split} loss")
        if f"{split}/perceptual" in history[0] or f"{split}/weighted_l1_ab" in history[0]:
            axes[0].plot(epochs, [row[f"{split}/l1_ab"] for row in history], "--", label=f"{split} L1")
    axes[0].legend()
    axes[0].set_title("Colorization loss")
    for ax, key, label in zip(axes[1:], ("psnr", "mae"), ("Validation PSNR (dB)", "Validation RGB MAE")):
        ax.plot(epochs, [row[f"val/{key}"] for row in history], label="val")
        ax.set_title(label)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    return _save(fig, path)
