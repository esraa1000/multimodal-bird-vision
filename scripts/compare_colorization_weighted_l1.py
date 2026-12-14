"""Compare color-weighted and reference colorizers on identical validation crops."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.config import load_config
from src.data import build_colorization_dataloaders
from src.data.colorization import AB_SCALE
from src.models.colorizer import grayscale_rgb
from src.tasks.colorization import ColorizationTask
from src.training.color_loss import lab_to_rgb_tensor
from src.visualization.plots import _save, plt


def latest(root, pattern):
    return max(root.glob(pattern), key=lambda path: path.stat().st_mtime)


@torch.inference_mode()
def compare(name, config, root, references):
    cfg = load_config(f"configs/color_{config}.yaml",
                      ["device=cuda", "data.num_workers=0", "data.eval_num_workers=0"])
    task = ColorizationTask(cfg)
    loader = build_colorization_dataloaders(cfg)["val"]
    evaluations = {
        "l1": latest(references, f"{name}_l1_eval-val_*"),
        "perceptual_002": latest(references, f"{name}_perceptual_002_eval-val_*"),
        "weighted_l1": latest(root, f"{name}_weighted_l1_eval-val_*"),
    }
    names = loader.dataset.file_names
    assert len(names) == 599
    results, models, image_scores = {}, {}, {}
    for variant, folder in evaluations.items():
        values = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        path = Path(values["checkpoint"])
        state = task._read_checkpoint(path)
        results[variant] = dict(backbone=name, variant=variant, epoch=state["epoch"],
                                **{k: values[k] for k in ("num_images", "psnr", "ssim", "mae")})
        model_cfg = state["config"]
        with (folder / "per_image.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert [row["file_name"] for row in rows] == names
        image_scores[variant] = np.array([float(row["psnr"]) for row in rows])
        models[variant] = task._load(path)[0]
        if variant == "l1":
            baseline_cfg = model_cfg
            baseline_encoder = {k: v for k, v in state["model_state"].items() if k.startswith("encoder.")}
        if variant == "weighted_l1":
            for key in ("model", "data", "seed", "device", "deterministic"):
                assert model_cfg[key] == baseline_cfg[key], (name, key)
            for key, value in baseline_cfg["train"].items():
                if key != "upload_checkpoint":
                    assert model_cfg["train"][key] == value, (name, key)
            assert model_cfg["train"]["color_weighted_l1"] is True
            assert all(torch.equal(state["model_state"][k], v) for k, v in baseline_encoder.items())

    # Use ground-truth chroma masks. These regions include the whole image, without bird masks.
    counts = {"vivid": 0, "neutral": 0}
    errors = {variant: {"vivid_ab_mae": 0., "neutral_ab_mae": 0., "neutral_predicted_chroma": 0.}
              for variant in evaluations}
    for lightness, target in loader:
        lightness, target = lightness.cuda(), target.cuda()
        chroma = target.norm(dim=1) * AB_SCALE
        vivid, neutral = chroma >= 55, chroma <= 10
        counts["vivid"] += int(vivid.sum())
        counts["neutral"] += int(neutral.sum())
        for variant, model in models.items():
            predicted = model(lightness)
            ab_error = (predicted - target).abs().mean(dim=1) * AB_SCALE
            errors[variant]["vivid_ab_mae"] += float(ab_error[vivid].sum())
            errors[variant]["neutral_ab_mae"] += float(ab_error[neutral].sum())
            errors[variant]["neutral_predicted_chroma"] += float((predicted.norm(dim=1)[neutral] * AB_SCALE).sum())
    for variant, values in errors.items():
        results[variant].update({key: value / counts[key.split("_", 1)[0]] for key, value in values.items()})
    del baseline_encoder
    delta = image_scores["weighted_l1"] - image_scores["l1"]
    indices = list(dict.fromkeys([*np.linspace(0, len(names)-1, 4, dtype=int),
                                 int(delta.argmax()), int(delta.argmin())]))
    details = {"pixels": counts, "images_improved_psnr_over_l1": int((delta > 0).sum()),
               "images_worse_psnr_than_l1": int((delta < 0).sum()),
               "grid_images": [{ "name": names[i], **{k: float(v[i]) for k, v in image_scores.items()}}
                               for i in indices]}
    (root / f"{name}_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    lightness, ab = map(torch.stack, zip(*(loader.dataset[i] for i in indices)))
    lightness, ab = lightness.cuda(), ab.cuda()
    columns = [grayscale_rgb(lightness).cpu(),
               *(lab_to_rgb_tensor(lightness, model(lightness)).cpu() for model in models.values()),
               lab_to_rgb_tensor(lightness, ab).cpu()]
    titles = ("Grayscale", "Plain L1", "Perceptual 0.02", "Color-weighted L1", "Original")
    fig, axes = plt.subplots(len(indices), 5, squeeze=False, figsize=(13, len(indices)*2.6))
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)
    for row, index in enumerate(indices):
        for col, (ax, images) in enumerate(zip(axes[row], columns)):
            ax.imshow(images[row].permute(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            if 1 <= col <= 3:
                ax.set_xlabel(f"{image_scores[list(evaluations)[col-1]][index]:.2f} dB")
        axes[row, 0].set_ylabel(names[index].split(".")[0].replace("_", " "), fontsize=8)
    fig.suptitle(f"{name.capitalize()} on matched validation images")
    _save(fig, root / f"{name}_matched_examples.png", rect=(0, 0, 1, .98))
    print(name, json.dumps(results, indent=2), flush=True)
    return list(results.values())


def main():
    root = Path("outputs/colorization_weighted_l1")
    refs = Path("outputs/colorization_perceptual_weight")
    rows = compare("scratch", "scratch", root, refs) + compare("efficientnet", "transfer", root, refs)
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
