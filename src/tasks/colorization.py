"""Task 2.1: train a U-Net, score a colorization checkpoint, or colorize an image."""

from __future__ import annotations

import csv
import json
from heapq import nlargest, nsmallest
from itertools import islice
from pathlib import Path

from PIL import Image
import torch
from torchvision.transforms.functional import to_pil_image
from tqdm.auto import tqdm

from src.config import Config, deep_merge
from src.data.colorization import build_colorization_dataloaders, build_colorization_transform
from src.evaluation.color_metrics import rgb_errors, rgb_ssim
from src.models.colorizer import grayscale_rgb
from src.models.factory import build_colorizer, load_encoder
from src.registry import MODELS, TASKS
from src.tasks.base import Task
from src.training.color_loss import lab_to_rgb_tensor
from src.training.color_trainer import ColorTrainer
from src.utils.device import get_device
from src.utils.paths import make_run_dir, resolve_path
from src.visualization.color_plots import plot_color_examples


@TASKS.register("colorization")
class ColorizationTask(Task):
    def train(self, tracker, run_dir: Path) -> dict:
        cfg = self.cfg
        device = get_device(cfg.get("device", "auto"))
        resume = cfg.train.get("resume")
        init = cfg.train.get("init_colorizer")
        state = None
        if resume:
            resume = resolve_path(resume)
            state = self._read_checkpoint(resume)
            saved = state["config"]
            if not state.get("optimizer_state") or not resume.with_name("best.pt").is_file():
                raise ValueError("Resume from last.pt with its companion best.pt in the same directory")
            for key in ("model", "data"):
                if cfg[key] != saved[key]:
                    raise ValueError(f"Resume requires the checkpoint's original {key} settings")
            if cfg.train.get("perceptual_weight", 0) != saved["train"].get("perceptual_weight", 0):
                raise ValueError("Resume requires the checkpoint's original loss")
            if cfg.train.get("color_weighted_l1", False) != saved["train"].get("color_weighted_l1", False):
                raise ValueError("Resume requires the checkpoint's original color weighting")
            arch = state["extra"]["encoder_arch"]
            encoder = MODELS.build(arch["name"], **arch["params"])
            state = None
        elif init:
            state = self._read_checkpoint(resolve_path(init))
            saved = state["config"]
            for key in ("img_size", "normalize", "split_file"):
                if cfg.data[key] != saved["data"][key]:
                    raise ValueError(f"Set data.{key} to match the starting colorizer")
            arch = state["extra"]["encoder_arch"]
            encoder = MODELS.build(arch["name"], **arch["params"])
        else:
            encoder, arch, data = load_encoder(cfg.model.encoder)
            for key in ("img_size", "normalize"):
                if key in data and data[key] != cfg.data[key]:
                    raise ValueError(f"Set data.{key}={data[key]} to match the encoder checkpoint")
        model = build_colorizer(cfg.model, encoder, cfg.data.normalize)
        if state is not None:
            model.load_state_dict(state["model_state"])
            del state
        loaders = build_colorization_dataloaders(cfg)
        trainer = ColorTrainer(model, loaders, cfg, tracker, run_dir, device, {"encoder_arch": arch})
        result = trainer.fit(resume_from=resume)

        state = self._read_checkpoint(result["checkpoint"])
        model.load_state_dict(state["model_state"])
        model.eval()
        lightness, target_ab = next(iter(loaders["val"]))
        lightness, target_ab = lightness[:6].to(device), target_ab[:6].to(device)
        with torch.inference_mode():
            predicted = lab_to_rgb_tensor(lightness, model(lightness))
            target = lab_to_rgb_tensor(lightness, target_ab)
            psnr = rgb_errors(predicted, target)["psnr"].tolist()
            examples = zip(grayscale_rgb(lightness).cpu(), predicted.cpu(), target.cpu(), psnr)
            figure = plot_color_examples(list(examples), run_dir / "validation_examples.png",
                                         "Validation examples from the selected checkpoint")
        tracker.log_figure(figure, name="validation_examples")
        return result

    @torch.inference_mode()
    def evaluate(self, checkpoint: Path, split: str, tracker, run_dir: Path) -> dict:
        model, saved, device = self._load(checkpoint)
        # Restore the image geometry and split, but allow local batch/worker overrides.
        cfg = Config(deep_merge(self.cfg.to_dict(), {"data": {
            k: saved["data"][k] for k in ("img_size", "split_file")}}))
        loader = build_colorization_dataloaders(cfg)[split]
        limit = cfg.get_path("eval.max_batches")
        count = len(loader) if limit is None else min(len(loader), int(limit))
        rows = []
        for lightness, target_ab in tqdm(islice(loader, count), total=count, desc=f"colorization {split}",
                                         disable=not cfg.train.get("progress", True)):
            lightness = lightness.to(device, non_blocking=True)
            target_ab = target_ab.to(device, non_blocking=True)
            predicted = lab_to_rgb_tensor(lightness, model(lightness))
            target = lab_to_rgb_tensor(lightness, target_ab)
            scores = rgb_errors(predicted, target)
            rows.extend(dict(psnr=p, mae=m, ssim=s) for p, m, s in zip(
                scores["psnr"].tolist(), scores["mae"].tolist(), rgb_ssim(predicted, target), strict=True))
        if not rows:
            raise RuntimeError("Colorization evaluation ran no batches")
        metrics = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
        metrics["num_images"] = len(rows)
        (run_dir / "metrics.json").write_text(json.dumps(
            {"split": split, "checkpoint": str(checkpoint), **metrics}, indent=2), encoding="utf-8")
        predictions = run_dir / "per_image.csv"
        with predictions.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["file_name", "psnr", "mae", "ssim"])
            writer.writeheader()
            writer.writerows({"file_name": name, **row} for name, row in zip(loader.dataset.file_names, rows))

        order = range(len(rows))
        def score(index):
            return rows[index]["psnr"]

        selections = {"examples": list(order[:6]), "examples_best": nlargest(6, order, key=score),
                      "examples_worst": nsmallest(6, order, key=score)}
        for name, indices in selections.items():
            lightness, target_ab = map(torch.stack, zip(*(loader.dataset[i] for i in indices)))
            lightness, target_ab = lightness.to(device), target_ab.to(device)
            predicted = lab_to_rgb_tensor(lightness, model(lightness)).cpu()
            target = lab_to_rgb_tensor(lightness, target_ab).cpu()
            examples = zip(grayscale_rgb(lightness).cpu(), predicted, target, map(score, indices))
            path = plot_color_examples(list(examples), run_dir / f"{name}.png",
                                       f"{split.capitalize()} {name.replace('_', ' ')}")
            tracker.log_figure(path, name=name)
        result = {f"{split}/{key}": value for key, value in metrics.items()}
        tracker.log_metrics(result)
        tracker.log_summary(result)
        tracker.log_artifact(predictions, name=f"colorization_{split}_per_image", kind="predictions")
        tracker.log_artifact(run_dir / "metrics.json", name=f"colorization_{split}_metrics", kind="evaluation")
        return result

    @torch.inference_mode()
    def predict(self, checkpoint: Path, image_path: Path, **options) -> dict:
        model, saved, device = self._load(checkpoint)
        transform = build_colorization_transform(False, saved["data"]["img_size"])
        with Image.open(image_path) as image:
            lightness, _ = transform(image)
        lightness = lightness.unsqueeze(0).to(device)
        predicted = lab_to_rgb_tensor(lightness, model(lightness))[0]
        run_dir = make_run_dir(options.get("output_dir") or self.cfg.get_path("paths.output_dir", "outputs"),
                               f"colorized_{image_path.stem}")
        path = run_dir / "colorized.png"
        to_pil_image(predicted.cpu()).save(path)
        to_pil_image(grayscale_rgb(lightness)[0].cpu()).save(run_dir / "grayscale.png")
        return {"colorized": str(path), "grayscale": str(run_dir / "grayscale.png")}

    @staticmethod
    def _read_checkpoint(path):
        state = torch.load(path, map_location="cpu", weights_only=False)  # trusted checkpoints only
        if state.get("config", {}).get("task") != "colorization" or "encoder_arch" not in state.get("extra", {}):
            raise ValueError(f"{path} is not a colorization checkpoint")
        return state

    def _load(self, checkpoint):
        state = self._read_checkpoint(checkpoint)
        saved, arch = state["config"], state["extra"]["encoder_arch"]
        encoder = MODELS.build(arch["name"], **arch["params"])
        model = build_colorizer(saved["model"], encoder, saved["data"]["normalize"])
        model.load_state_dict(state["model_state"])
        device = get_device(self.cfg.get("device", "auto"))
        return model.to(device).eval(), saved, device
