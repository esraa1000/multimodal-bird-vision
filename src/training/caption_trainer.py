"""Training loop for the caption decoder (teacher forcing + caption-metric model selection).

    batches = build_caption_batches(model, loaders, cfg, device)   # cached features by default
    trainer = CaptionTrainer(model, batches, vocab, cfg, tracker, run_dir, device)
    result = trainer.fit()                          # or fit(resume_from=".../last.pt")

Each epoch:

1. **train**: teacher forcing. The decoder sees ``captions[:, :-1]`` (``<sos>`` + true words)
   and learns to predict ``captions[:, 1:]`` (true words + ``<eos>``) with cross-entropy over
   real words only (``<pad>`` ignored). By default every caption of every image, read from
   cached encoder features (see ``src.training.caption_batches``).
2. **val loss**: the same on the first caption of each validation image.
3. **val captions** (every ``train.eval_every`` epochs): the model writes captions on its own
   (greedy, no teacher forcing) and BLEU / ROUGE-L / CIDEr-D are computed against all ten
   references. This measures what we actually want; the loss alone does not.

``best.pt`` is the epoch with the best ``train.select_metric`` (default ``val/cider``); early
stopping watches the same metric. The encoder is frozen, so only the decoder is optimized.

Config keys (``train`` section): epochs, lr, weight_decay, optimizer, scheduler, warmup_epochs,
min_lr, label_smoothing, amp, grad_clip, early_stopping_patience, max_batches, eval_every,
eval_max_batches, select_metric, upload_checkpoint, progress.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.data.captions import Vocabulary
from src.evaluation.caption_metrics import caption_metrics
from src.models.caption import CaptionModel, caption_loss
from src.tracking import Tracker
from src.training.optim import build_optimizer, build_scheduler
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.visualization.caption_plots import plot_caption_curves


@torch.no_grad()
def generate_captions(model: CaptionModel, batches, vocab: Vocabulary, device: torch.device,
                      beam_size: int = 1, max_batches: int | None = None, progress: bool = False,
                      length_penalty: float = 0.7):
    """Caption every image -> ``(hypotheses, references, file_names)``.

    ``batches`` yields ``(memory, references, file_names)``: from cached features
    (``provider.val_ref_batches()``) or from a ``*_refs`` loader via ``encode_ref_batches``.
    """
    hyps, refs, names = [], [], []
    max_len = vocab.max_len + 1          # words + <eos>
    for i, (memory, references, file_names) in enumerate(
            tqdm(batches, desc=f"captioning (beam {beam_size})", leave=False, disable=not progress)):
        if max_batches and i >= max_batches:
            break
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            ids = model.generate_from_memory(memory, max_len, beam_size, length_penalty)
        hyps.extend(vocab.decode(row) for row in ids)
        refs.extend(references)
        names.extend(file_names)
    return hyps, refs, names


class CaptionTrainer:
    def __init__(self, model: CaptionModel, batches, vocab: Vocabulary, cfg, tracker: Tracker,
                 run_dir: str | Path, device: torch.device, checkpoint_extra: dict | None = None):
        """``batches``: a provider from ``src.training.caption_batches`` (cached or on the fly)."""
        self.cfg, self.t = cfg, cfg.train
        self.device = device
        self.model = model.to(device)
        self.batches, self.vocab = batches, vocab
        self.tracker = tracker
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_extra = {"vocab": vocab.itos, "vocab_max_len": vocab.max_len,
                                 "vocab_min_freq": vocab.min_freq, **(checkpoint_extra or {})}

        self.epochs = int(self.t.epochs)
        self.optimizer = build_optimizer(self.model, self.t)
        self.scheduler = build_scheduler(self.optimizer, self.t, self.epochs)
        self.use_amp = bool(self.t.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.grad_clip = self.t.get("grad_clip")
        self.max_batches = self.t.get("max_batches")
        self.label_smoothing = float(self.t.get("label_smoothing", 0.0))
        self.eval_every = int(self.t.get("eval_every", 1))
        self.select_metric = self.t.get("select_metric", "val/cider")

        self.history: list[dict] = []
        self.best_score = -math.inf
        self.best_epoch = 0
        self.bad_epochs = 0
        self.start_epoch = 1

    # ------------------------------------------------------------------ public

    def fit(self, resume_from: str | Path | None = None) -> dict:
        if resume_from:
            self._resume(Path(resume_from))
        n_params = sum(p.numel() for p in self.model.parameters())
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[caption] {n_params / 1e6:.2f}M parameters ({n_trainable / 1e6:.2f}M trainable, "
              f"encoder frozen) | device={self.device} amp={self.use_amp} | "
              f"epochs {self.start_epoch}..{self.epochs} | selecting on {self.select_metric}")

        patience = self.t.get("early_stopping_patience")
        stopped_early = False
        t_start = time.time()
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            lr = self.optimizer.param_groups[-1]["lr"]
            train_stats = self._run_epoch(self.batches.train_batches(epoch), True,
                                          f"epoch {epoch}/{self.epochs} train", self.batches.num_train_batches())
            val_stats = self._run_epoch(self.batches.val_batches(), False, f"epoch {epoch}/{self.epochs} val")
            if self.scheduler is not None:
                self.scheduler.step()

            metrics = {**{f"train/{k}": v for k, v in train_stats.items()},
                       **{f"val/{k}": v for k, v in val_stats.items()}}
            evaluated = epoch % self.eval_every == 0 or epoch == self.epochs
            if evaluated:
                hyps, refs, _ = generate_captions(self.model, self.batches.val_ref_batches(), self.vocab,
                                                  self.device, beam_size=1,
                                                  max_batches=self.t.get("eval_max_batches"),
                                                  progress=self.t.get("progress", True))
                metrics.update({f"val/{k}": v for k, v in caption_metrics(hyps, refs).items()})
                print(f"[caption] epoch {epoch}: val/loss={val_stats['loss']:.3f} "
                      f"bleu4={metrics['val/bleu4']:.3f} cider={metrics['val/cider']:.3f} | e.g. \"{hyps[0]}\"")
            metrics.update({"lr": lr, "epoch": epoch, "time/epoch_s": round(time.time() - t0, 1)})
            self.tracker.log_metrics(metrics, step=epoch)
            self.history.append(metrics)

            if self.select_metric in metrics:
                score = metrics[self.select_metric]
                if self.select_metric.endswith("loss"):
                    score = -score                # lower loss is better
                if score > self.best_score:
                    self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
                    self._save(self.run_dir / "best.pt", epoch, metrics, for_resume=False)
                else:
                    self.bad_epochs += 1
            elif evaluated:
                raise KeyError(f"train.select_metric '{self.select_metric}' is not logged. "
                               f"Available: {sorted(metrics)}")
            self._save(self.run_dir / "last.pt", epoch, metrics, for_resume=True)

            if patience and self.bad_epochs >= patience:
                print(f"[caption] early stopping: {self.select_metric} has not improved for "
                      f"{patience} evaluations")
                stopped_early = True
                break
        return self._finish(stopped_early, time.time() - t_start, n_params)

    # --------------------------------------------------------------- one epoch

    def _run_epoch(self, batches, train: bool, desc: str, total: int | None = None) -> dict:
        self.model.train(train)
        total_loss, correct, words = 0.0, 0, 0
        bar = tqdm(batches, desc=desc, total=total, leave=False, disable=not self.t.get("progress", True))
        with torch.set_grad_enabled(train):
            for i, (memory, captions) in enumerate(bar):
                if self.max_batches and i >= self.max_batches:
                    break
                inputs, targets = captions[:, :-1], captions[:, 1:]
                with torch.autocast(self.device.type, enabled=self.use_amp):
                    logits = self.model.decoder(memory.float(), inputs)
                loss = caption_loss(logits, targets, self.label_smoothing if train else 0.0)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Loss became {loss.item()} ({desc}). Try a lower learning rate.")
                if train:
                    self._step(loss)

                real = targets != 0
                n = int(real.sum())
                total_loss += loss.item() * n
                correct += int(((logits.argmax(-1) == targets) & real).sum())
                words += n
                bar.set_postfix(loss=f"{total_loss / words:.3f}")
        if words == 0:
            raise RuntimeError(f"No batches were run ({desc}): the data loader is empty.")
        mean = total_loss / words
        # Perplexity: exp(cross-entropy), "how many words the model hesitates between" on average.
        return {"loss": mean, "perplexity": math.exp(min(mean, 50)), "word_acc": correct / words}

    def _step(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if self.grad_clip:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip))
        self.scaler.step(self.optimizer)
        self.scaler.update()

    # ------------------------------------------------------------- checkpoints

    def _save(self, path: Path, epoch: int, metrics: dict, for_resume: bool) -> None:
        extra = {**self.checkpoint_extra, "best_score": self.best_score, "best_epoch": self.best_epoch,
                 "select_metric": self.select_metric}
        if for_resume:
            extra.update(bad_epochs=self.bad_epochs, history=self.history,
                         scaler_state=self.scaler.state_dict())
        save_checkpoint(path, self.model, optimizer=self.optimizer if for_resume else None,
                        scheduler=self.scheduler if for_resume else None, epoch=epoch,
                        metrics=metrics, config=self.cfg.to_dict(), extra=extra)

    def _resume(self, path: Path) -> None:
        state = load_checkpoint(path, self.model, self.optimizer, self.scheduler, map_location=self.device)
        extra = state.get("extra", {})
        if extra.get("vocab") and extra["vocab"] != self.vocab.itos:
            raise ValueError(f"{path} was trained with a different vocabulary")
        self.start_epoch = int(state["epoch"]) + 1
        self.best_score = extra.get("best_score", -math.inf)
        self.best_epoch = extra.get("best_epoch", 0)
        self.bad_epochs = extra.get("bad_epochs", 0)
        self.history = list(extra.get("history", []))
        if extra.get("scaler_state"):
            self.scaler.load_state_dict(extra["scaler_state"])
        old_best, new_best = path.parent / "best.pt", self.run_dir / "best.pt"
        if old_best.is_file() and old_best.resolve() != new_best.resolve():
            shutil.copy2(old_best, new_best)
        for metrics in self.history:
            self.tracker.log_metrics(metrics, step=metrics["epoch"])
        print(f"[caption] resumed from {path}: continuing at epoch {self.start_epoch}")

    # ----------------------------------------------------------------- the end

    def _finish(self, stopped_early: bool, elapsed_s: float, n_params: int) -> dict:
        best_value = -self.best_score if self.select_metric.endswith("loss") else self.best_score
        summary = {f"best/{self.select_metric.replace('/', '_')}": best_value,
                   "best/epoch": self.best_epoch,
                   "epochs_trained": self.history[-1]["epoch"] if self.history else 0,
                   "stopped_early": stopped_early, "model/params": n_params,
                   "model/trainable_params": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                   "time/train_s": round(elapsed_s, 1)}
        self.tracker.log_summary(summary)
        if self.history:
            curves = plot_caption_curves(self.history, self.run_dir / "training_curves.png")
            self.tracker.log_figure(curves, name="training_curves")
        best = self.run_dir / "best.pt"
        if best.is_file() and self.t.get("upload_checkpoint", True):
            self.tracker.log_artifact(best, name="best_model", kind="model")
        return {**summary, "checkpoint": str(best), "last_checkpoint": str(self.run_dir / "last.pt")}
