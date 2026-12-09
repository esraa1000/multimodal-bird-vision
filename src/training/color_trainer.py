"""Colorization training with the shared optimizer, checkpoint and tracking loop."""

from itertools import islice

import torch
from tqdm.auto import tqdm

from src.evaluation.color_metrics import rgb_errors
from src.training.color_loss import ColorLoss, lab_to_rgb_tensor
from src.training.trainer import Trainer
from src.visualization.color_plots import plot_color_curves


class ColorTrainer(Trainer):
    selection_metric = "psnr"

    def __init__(self, model, loaders, cfg, tracker, run_dir, device, checkpoint_extra):
        loss = ColorLoss(float(cfg.train.get("perceptual_weight", 0)),
                         color_weighted_l1=cfg.train.get("color_weighted_l1", False)).to(device).eval()
        super().__init__(model, loaders["train"], loaders["val"], cfg, tracker, run_dir, device,
                         loss_fn=loss, checkpoint_extra=checkpoint_extra)

    def _run_epoch(self, loader, train: bool, desc: str) -> dict:
        self.model.train(train)
        totals = {}
        seen = 0
        count = len(loader) if self.max_batches is None else min(len(loader), int(self.max_batches))
        bar = tqdm(islice(loader, count), total=count, desc=desc, leave=False,
                   disable=not self.t.get("progress", True))
        with torch.set_grad_enabled(train):
            for lightness, target_ab in bar:
                lightness = lightness.to(self.device, non_blocking=True)
                target_ab = target_ab.to(self.device, non_blocking=True)
                with torch.autocast(self.device.type, enabled=train and self.use_amp):
                    predicted_ab = self.model(lightness)
                    loss, components = self.loss_fn(lightness, predicted_ab, target_ab)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite colorization loss ({desc})")
                if train:
                    self._step(loss)
                n = lightness.size(0)
                values = {"loss": loss.detach(), **components}
                if not train:
                    predicted = lab_to_rgb_tensor(lightness, predicted_ab)
                    target = lab_to_rgb_tensor(lightness, target_ab)
                    values.update({key: value.mean() for key, value in rgb_errors(predicted, target).items()})
                for key, value in values.items():
                    totals[key] = totals.get(key, 0.0) + value * n
                seen += n
        if not seen:
            raise RuntimeError(f"No batches were run ({desc})")
        return {key: float(value / seen) for key, value in totals.items()}

    def _plot_curves(self):
        return plot_color_curves(self.history, self.run_dir / "training_curves.png")
