"""Task 2.2: image captioning with a frozen encoder and an autoregressive decoder.

    python -m src.cli train    --config configs/caption_lstm_attention.yaml
    python -m src.cli evaluate --config configs/caption_lstm_attention.yaml --ckpt <run>/best.pt --split test
    python -m src.cli predict  --config configs/caption_lstm_attention.yaml --ckpt <run>/best.pt --image bird.jpg
    python -m src.cli predict  ... --image bird.jpg --attention     # + where it looked for each word

A caption checkpoint holds the whole model (frozen encoder + decoder), the vocabulary and the
encoder architecture, so ``evaluate`` and ``predict`` need neither the Milestone 1 checkpoint
nor ``vocab.json``; image size and normalization also come from the checkpoint.
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import Config, deep_merge
from src.data import build_caption_dataloaders
from src.data.captions import VOCAB_FILE, Vocabulary
from src.data.transforms import build_transforms, get_mean_std
from src.evaluation.caption_metrics import caption_metrics, cider_d
from src.models.caption import build_caption_model, load_encoder
from src.registry import MODELS, TASKS
from src.tasks.base import Task
from src.training.caption_batches import build_caption_batches, encode_ref_batches
from src.training.caption_trainer import CaptionTrainer, generate_captions
from src.utils.device import get_device
from src.utils.paths import make_run_dir, resolve_path
from src.visualization.caption_plots import denormalize, plot_attention_map, plot_caption_examples


def _plain(section) -> dict:
    return copy.deepcopy(section.to_dict() if hasattr(section, "to_dict") else dict(section or {}))


@TASKS.register("caption")
class CaptionTask(Task):

    # ------------------------------------------------------------------ train

    def train(self, tracker, run_dir: Path) -> dict:
        cfg = self.cfg
        device = get_device(cfg.get("device", "auto"))
        model_cfg = _plain(cfg.model)
        encoder, arch, encoder_data = load_encoder(model_cfg.get("encoder", {}))
        # The encoder only works on images prepared the way it was trained.
        for key in ("img_size", "normalize"):
            if key in encoder_data and cfg.data.get(key) != encoder_data[key]:
                print(f"[caption] data.{key}: {cfg.data.get(key)} -> {encoder_data[key]} (from the encoder checkpoint)")
                cfg.set_path(f"data.{key}", encoder_data[key])

        vocab = Vocabulary.load(resolve_path(cfg.data.get("vocab_file", VOCAB_FILE)))
        loaders = build_caption_dataloaders(cfg)
        model = build_caption_model(model_cfg, len(vocab), cfg.data.get("img_size", 224), encoder)
        model.to(device)
        batches = build_caption_batches(model, loaders, cfg, device)
        trainer = CaptionTrainer(model, batches, vocab, cfg, tracker, run_dir, device,
                                 checkpoint_extra={"encoder_arch": arch})
        return trainer.fit(resume_from=cfg.train.get("resume"))

    # --------------------------------------------------------------- evaluate

    def evaluate(self, checkpoint: Path, split: str, tracker, run_dir: Path) -> dict:
        model, vocab, ckpt_cfg, device = self._load(checkpoint)
        data = ckpt_cfg.get("data", {})
        cfg = Config(deep_merge(self.cfg.to_dict(), {"data": {
            "img_size": data.get("img_size", 224), "normalize": data.get("normalize", "imagenet")}}))
        loader = build_caption_dataloaders(cfg)[f"{split}_refs"]

        ev = cfg.get("eval", {}) or {}
        beam_size = int(ev.get("beam_size", 3))
        length_penalty = float(ev.get("length_penalty", 0.7))
        hyps, refs, names = generate_captions(model, encode_ref_batches(model, loader, device), vocab, device, beam_size,
                                              max_batches=ev.get("max_batches"), progress=True,
                                              length_penalty=length_penalty)
        metrics = caption_metrics(hyps, refs)
        _, per_image = cider_d(hyps, refs)

        run_dir = Path(run_dir)
        predictions = self._write_predictions(run_dir / "captions.csv", names, hyps, refs, per_image)
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump({"split": split, "checkpoint": str(checkpoint), "beam_size": beam_size,
                       "length_penalty": length_penalty, "images": len(hyps), **metrics}, f, indent=2)

        result = {f"{split}/{k}": v for k, v in metrics.items()}
        tracker.log_metrics(result)
        tracker.log_summary(result)
        tracker.log_artifact(predictions, name=f"captions_{split}", kind="predictions")
        for kind, order in (("best", np.argsort(per_image)[::-1]), ("worst", np.argsort(per_image))):
            figure = self._examples_figure(loader.dataset, data, order[:8], hyps, refs, per_image,
                                           run_dir / f"examples_{kind}.png",
                                           f"{kind.capitalize()} captions on {split} (beam {beam_size})")
            tracker.log_figure(figure, name=f"examples_{kind}")
        return result

    # ---------------------------------------------------------------- predict

    def predict(self, checkpoint: Path, image_path: Path, **options) -> dict:
        model, vocab, ckpt_cfg, device = self._load(checkpoint)
        data = ckpt_cfg.get("data", {})
        transform = build_transforms(False, data.get("img_size", 224), "none", data.get("normalize", "imagenet"))
        with Image.open(image_path) as source:
            x = transform(source.convert("RGB")).unsqueeze(0).to(device)
        beam_size = options.get("beam_size") or int((self.cfg.get("eval", {}) or {}).get("beam_size", 3))
        greedy = vocab.decode(model.generate(x, vocab.max_len + 1, beam_size=1)[0])
        beam_ids = model.generate(x, vocab.max_len + 1, beam_size=beam_size)[0]
        beam = vocab.decode(beam_ids)
        result = {"image": str(image_path), "caption": beam, "beam_size": beam_size, "greedy_caption": greedy}
        if options.get("attention") and not beam_ids:
            result["attention_map"] = None    # an empty caption has no words to explain
        elif options.get("attention"):
            result["attention_map"] = str(self._attention_figure(model, x, beam_ids, vocab, data, image_path,
                                                                 beam_size, options.get("output_dir")))
        return result

    def _attention_figure(self, model, x, ids, vocab, data_cfg, image_path, beam_size, output_dir) -> Path:
        """Feed the generated caption back through the decoder (teacher forcing gives exactly the
        attention the model had while generating, because the decoder is causal) and plot it."""
        if not getattr(model.decoder, "attention", False):
            raise ValueError("--attention needs a decoder with attention (lstm_decoder with attention: true)")
        tokens = torch.tensor([[vocab.sos_id, *ids]], device=x.device)
        with torch.no_grad():
            memory = model.encode(x)
            model.decoder(memory, tokens)
            latent = model.encoder.forward_features(x)
        attention = model.decoder.last_attention[0].cpu().numpy()        # (words, h*w); step t wrote ids[t]
        grid = tuple(latent.shape[-2:])
        mean, std = get_mean_std(data_cfg.get("normalize", "imagenet"))
        out_dir = make_run_dir(output_dir or self.cfg.get_path("paths.output_dir", "outputs"),
                               f"attention_{Path(image_path).stem}")
        words = [vocab.itos[i] for i in ids]
        return plot_attention_map(denormalize(x, mean, std)[0], words, attention, grid,
                                  out_dir / "attention.png",
                                  f"\"{' '.join(words)}\" (beam {beam_size}, {grid[0]}x{grid[1]} grid)")

    # ---------------------------------------------------------------- helpers

    def _load(self, checkpoint: Path):
        """Rebuild encoder + decoder as trained (no ImageNet download) and load the weights."""
        device = get_device(self.cfg.get("device", "auto"))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)   # only open trusted files
        ckpt_cfg, extra = state.get("config") or self.cfg.to_dict(), state.get("extra", {})
        if "vocab" not in extra or "encoder_arch" not in extra:
            raise ValueError(f"{checkpoint} is not a caption checkpoint (no vocabulary/encoder in it)")
        vocab = Vocabulary(extra["vocab"][4:], extra.get("vocab_min_freq", 3), extra.get("vocab_max_len", 32))
        arch = extra["encoder_arch"]
        encoder = MODELS.build(arch["name"], **arch.get("params", {}))
        model = build_caption_model(ckpt_cfg["model"], len(vocab), ckpt_cfg.get("data", {}).get("img_size", 224),
                                    encoder)
        model.load_state_dict(state["model_state"])
        return model.to(device).eval(), vocab, ckpt_cfg, device

    @staticmethod
    def _write_predictions(path: Path, names, hyps, refs, per_image) -> Path:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file_name", "generated", "cider", "reference_1", "reference_2", "reference_3"])
            for name, hyp, ref, score in zip(names, hyps, refs, per_image):
                writer.writerow([name, hyp, round(score, 4), *ref[:3]])
        return path

    @staticmethod
    def _examples_figure(dataset, data_cfg, indices, hyps, refs, scores, out_path, title) -> Path:
        mean, std = get_mean_std(data_cfg.get("normalize", "imagenet"))
        images = torch.stack([dataset[int(i)][0] for i in indices])
        return plot_caption_examples(denormalize(images, mean, std), [hyps[i] for i in indices],
                                     [refs[i] for i in indices], [scores[i] for i in indices],
                                     out_path, title)
