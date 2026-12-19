"""Model loading and step-by-step inference for the demo UI.

Everything here reuses the project code (``src/``): the same transforms, models, Grad-CAM,
Lab conversion, decoding and metrics as the command line tool. The extra work is only
*recording intermediate results* (preprocessing steps, feature maps, decoding steps) so the
UI can show them.
"""

from __future__ import annotations

import csv
import json
import math
import os
import threading
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from demo.imaging import colormap, overlay, rgb_array_to_image, tensor_to_image, to_data_url, upscale
from src.config import load_config
from src.data.captions import clean_caption, split_description
from src.data.colorization import build_colorization_transform
from src.data.download import load_cub
from src.data.transforms import build_transforms, get_mean_std
from src.evaluation.caption_metrics import rouge_l_per_image
from src.evaluation.color_metrics import rgb_errors, rgb_ssim
from src.models.caption import EOS_ID, PAD_ID, SOS_ID
from src.models.colorizer import grayscale_rgb
from src.tasks.captioning import CaptionTask
from src.tasks.classification import ClassificationTask
from src.tasks.colorization import ColorizationTask
from src.training.color_loss import lab_to_rgb_tensor
from src.utils.paths import get_data_dir
from src.visualization.gradcam import compute_gradcam

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((Path(__file__).with_name("models.json")).read_text(encoding="utf-8"))
MODELS_DIR = Path(os.environ.get("MBV_MODELS_DIR", ROOT / "demo_models"))
LOCK = threading.Lock()          # one heavy model call at a time (CPU friendly)


def checkpoint_path(entry: dict) -> Path:
    for base in (MODELS_DIR, ROOT):
        path = Path(base) / entry["path"]
        if path.is_file():
            return path
    raise FileNotFoundError(f"Checkpoint {entry['path']} not found in {MODELS_DIR} or the repository root")


def available(task: str) -> dict:
    out = {}
    for key, entry in MODELS[task].items():
        try:
            checkpoint_path(entry)
            out[key] = {k: v for k, v in entry.items() if k != "path"}
        except FileNotFoundError:
            pass
    return out


# The static export (demo/export_static.py) sets this to "JPEG" to keep the files small.
IMAGE_FORMAT = os.environ.get("MBV_IMAGE_FORMAT", "PNG")


def img_url(image: Image.Image, size: int | None = None, fmt: str = "PNG") -> str:
    if size:
        image = image.copy()
        image.thumbnail((size, size))
    return to_data_url(image, "JPEG" if IMAGE_FORMAT == "JPEG" else fmt)


# ================================================================== dataset

class CubData:
    """The three splits used by every task: train / val (from the seed-42 split) and test."""

    def __init__(self):
        cfg = load_config(ROOT / "configs" / "base.yaml")
        data_dir = Path(os.environ.get("MBV_DATA_DIR") or get_data_dir(cfg.get("paths", {})))
        self.hf = {"train": load_cub(data_dir, "train"), "test": load_cub(data_dir, "test")}
        self.class_names = self.hf["train"].features["label"].names
        split = json.loads((ROOT / "configs" / "data" / "split_seed42.json").read_text(encoding="utf-8"))
        self.items: dict[str, list[tuple[str, int]]] = {}
        names = {s: list(self.hf[s]["file_name"]) for s in self.hf}
        labels = {s: list(self.hf[s]["label"]) for s in self.hf}
        row_of = {s: {n: i for i, n in enumerate(names[s])} for s in self.hf}
        for name in ("train", "val"):
            self.items[name] = [("train", row_of["train"][n]) for n in split[name]]
        self.items["test"] = [("test", i) for i in range(len(names["test"]))]
        self.meta = {s: [{"split": s, "index": k, "file_name": names[src][row], "label": labels[src][row],
                          "species": self.class_names[labels[src][row]]}
                         for k, (src, row) in enumerate(rows)] for s, rows in self.items.items()}
        self.gray = set()
        for s in ("train", "test"):
            path = ROOT / "reports" / "eda" / f"image_info_{s}.csv"
            if path.is_file():
                with open(path, newline="", encoding="utf-8") as f:
                    self.gray |= {r["file_name"] for r in csv.DictReader(f) if r["mode"] == "L"}
        self._descriptions = {s: None for s in self.hf}

    def record(self, split: str, index: int) -> dict:
        src, row = self.items[split][index]
        rec = self.hf[src][row]
        return {**self.meta[split][index], "image": rec["image"].convert("RGB"),
                "description": rec.get("description", ""), "grayscale_original": rec["file_name"] in self.gray}

    def search(self, split: str, species: int | None, query: str, offset: int, limit: int) -> dict:
        rows = self.meta[split]
        if species is not None:
            rows = [r for r in rows if r["label"] == species]
        if query:
            q = query.lower().replace(" ", "_")
            rows = [r for r in rows if q in r["file_name"].lower()]
        return {"total": len(rows), "items": rows[offset:offset + limit]}

    def references(self, split: str) -> list[list[str]]:
        """Cleaned reference captions of every image in a split (for CIDEr-D document frequency)."""
        src = "test" if split == "test" else "train"
        if self._descriptions[src] is None:
            self._descriptions[src] = list(self.hf[src]["description"])
        desc = self._descriptions[src]
        return [[clean_caption(c) for c in split_description(desc[row])] for _, row in self.items[split]]


@lru_cache(maxsize=1)
def data() -> CubData:
    return CubData()


# ================================================================== shared preprocessing view

def geometry_steps(image: Image.Image) -> tuple[list[dict], Image.Image]:
    """Resize (short side 256) + centre crop 224: exactly the validation/test transform."""
    resized = T.Resize(256)(image)
    crop = T.CenterCrop(224)(resized)
    steps = [
        {"title": "Original photo", "size": list(image.size), "image": img_url(image, 360, "JPEG"),
         "note": "As stored in CUB-200-2011 (longest side at most 500 px)."},
        {"title": "Resize", "size": list(resized.size), "image": img_url(resized, 360, "JPEG"),
         "note": "Short side scaled to 256 px; the aspect ratio is kept."},
        {"title": "Centre crop", "size": list(crop.size), "image": img_url(crop, None, "JPEG"),
         "note": "The central 224 x 224 square is what every model sees."},
    ]
    return steps, crop


def normalized_view(x: torch.Tensor, normalize: str) -> dict:
    mean, std = get_mean_std(normalize)
    channels = [img_url(colormap(x[c].numpy(), "RdBu_r", -2.5, 2.5)) for c in range(3)]
    return {"normalize": normalize, "mean": [round(m, 4) for m in mean], "std": [round(s, 4) for s in std],
            "channels": channels, "tensor_mean": round(float(x.mean()), 3), "tensor_std": round(float(x.std()), 3),
            "shape": list(x.shape)}


@torch.no_grad()
def stage_maps(encoder, x: torch.Tensor, max_stages: int = 5) -> list[dict]:
    """Every encoder stage: its shape, the mean activation map and its 4 strongest channels."""
    skips, latent = encoder.forward_multiscale(x)
    maps = list(skips) + [latent]
    out = []
    for i, fmap in enumerate(maps[-max_stages:]):
        f = fmap[0].float()
        mean_map = f.abs().mean(0).numpy()
        strongest = f.mean(dim=(1, 2)).topk(min(4, f.shape[0])).indices.tolist()
        out.append({
            "name": "final feature map" if i == len(maps[-max_stages:]) - 1 else f"stage {i + 1}",
            "shape": list(f.shape),
            "mean": img_url(upscale(colormap(mean_map, "viridis"), 120)),
            "channels": [{"index": c, "image": img_url(upscale(colormap(f[c].numpy(), "viridis"), 72))}
                         for c in strongest],
        })
    return out


# ================================================================== classification

@lru_cache(maxsize=None)
def classifier(key: str):
    task = ClassificationTask(load_config(ROOT / "configs" / "cls_smoke.yaml", ["tracker.name=local", "device=cpu"]))
    return task._load(checkpoint_path(MODELS["classification"][key]))


def param_counts(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    encoder = sum(p.numel() for p in model.encoder.parameters())
    return {"total": total, "encoder": encoder, "head": total - encoder}


@lru_cache(maxsize=64)
@torch.no_grad()
def classify(split: str, index: int) -> dict:
    rec = data().record(split, index)
    steps, crop = geometry_steps(rec["image"])
    models, normalized = [], {}
    for key in available("classification"):
        with LOCK:
            model, cfg, names, _ = classifier(key)
            normalize = cfg.get("data", {}).get("normalize", "dataset")
            x = build_transforms(False, 224, "none", normalize)(rec["image"]).unsqueeze(0)
            if normalize not in normalized:
                normalized[normalize] = normalized_view(x[0], normalize)
            cam = compute_gradcam(model, x)
            probs = cam["logits"].softmax(dim=1)[0]
            conf, idx = probs.topk(5)
            stages = stage_maps(model.encoder, x)
            latent = model.encoder.forward_features(x)
            pooled = latent.mean(dim=(2, 3))[0]
        top5 = [{"class_id": int(i), "name": names[i], "p": round(float(c), 4)} for c, i in zip(conf, idx)]
        models.append({
            "key": key, **MODELS["classification"][key], "path": None,
            "normalize": normalize, "top5": top5, "prediction": top5[0],
            "correct": top5[0]["class_id"] == rec["label"],
            "true_rank": int((probs > probs[rec["label"]]).sum()) + 1,
            "true_p": round(float(probs[rec["label"]]), 4),
            "gradcam": img_url(overlay(crop, cam["heatmap"].numpy(), 0.45)),
            "gradcam_raw": img_url(upscale(colormap(cam["heatmap"].numpy()[::32, ::32], "jet"), 112)),
            "feature_map_size": cam["feature_map_size"], "stages": stages,
            "pooled": {"dim": int(pooled.numel()), "preview": [round(float(v), 3) for v in pooled[:48]]},
            "params": param_counts(model),
        })
    return {"sample": public(rec), "steps": steps, "normalized": list(normalized.values()), "models": models}


def public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("image", "description")}


# ================================================================== data / augmentation

@torch.no_grad()
def augment(split: str, index: int) -> dict:
    rec = data().record(split, index)
    mean, std = get_mean_std("dataset")
    m, s = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    out = {}
    for level in ("none", "light", "strong"):
        tf = build_transforms(level != "none", 224, level, "dataset")
        out[level] = [img_url(tensor_to_image(tf(rec["image"]) * s + m), None, "JPEG") for _ in range(1 if level == "none" else 4)]
    return {"sample": public(rec), "augment": out}


# ================================================================== colorization

@lru_cache(maxsize=None)
def colorizer(key: str):
    task = ColorizationTask(load_config(ROOT / "configs" / "color_smoke.yaml", ["tracker.name=local", "device=cpu"]))
    return task._load(checkpoint_path(MODELS["colorization"][key]))


def chroma_only(L: torch.Tensor, ab: torch.Tensor, keep: int) -> Image.Image:
    """Show one Lab channel as colour: constant lightness, the other chroma channel set to 0."""
    ab = ab.clone()
    ab[:, 1 - keep] = 0
    return tensor_to_image(lab_to_rgb_tensor(torch.full_like(L, 0.4), ab)[0])


@lru_cache(maxsize=64)
@torch.no_grad()
def colorize(split: str, index: int) -> dict:
    rec = data().record(split, index)
    steps, crop = geometry_steps(rec["image"])
    L, ab = build_colorization_transform(False, 224)(rec["image"])
    L, ab = L[None], ab[None]
    target = lab_to_rgb_tensor(L, ab)
    gray = grayscale_rgb(L)
    lab = {"L": img_url(tensor_to_image(gray[0])), "a": img_url(chroma_only(L, ab, 0)),
           "b": img_url(chroma_only(L, ab, 1)), "ground_truth": img_url(tensor_to_image(target[0])),
           "L_range": [round(float(L.min() * 50 + 50), 1), round(float(L.max() * 50 + 50), 1)],
           "ab_range": [round(float(ab.min() * 110), 1), round(float(ab.max() * 110), 1)]}
    models = []
    for key in available("colorization"):
        with LOCK:
            model, saved, _ = colorizer(key)
            mean, std = model.mean, model.std
            x = (grayscale_rgb(L) - mean) / std
            skips, latent = model.encoder.forward_multiscale(x)
            pred_ab = model(L).float()
        pred = lab_to_rgb_tensor(L, pred_ab)
        err = rgb_errors(pred, target)
        error_map = (pred - target).abs().mean(dim=1)[0].numpy()
        models.append({
            "key": key, **MODELS["colorization"][key], "path": None,
            "normalize": saved["data"].get("normalize"),
            "encoder_input": img_url(tensor_to_image(gray[0])),
            "encoder_maps": [{"shape": list(f.shape[1:])} for f in [*skips, latent]],
            "decoder_blocks": len(model.blocks),
            "pred_a": img_url(chroma_only(L, pred_ab, 0)), "pred_b": img_url(chroma_only(L, pred_ab, 1)),
            "output": img_url(tensor_to_image(pred[0])),
            "error": img_url(colormap(error_map, "magma", 0.0, 0.4)),
            "metrics": {"psnr": round(float(err["psnr"][0]), 2), "mae": round(float(err["mae"][0]), 4),
                        "ssim": round(rgb_ssim(pred, target)[0], 4)},
            "mean_chroma": round(float(pred_ab.norm(dim=1).mean() * 110), 2),
        })
    return {"sample": public(rec), "steps": steps, "lab": lab, "models": models,
            "true_mean_chroma": round(float(ab.norm(dim=1).mean() * 110), 2)}


# ================================================================== captioning

@lru_cache(maxsize=None)
def captioner(key: str):
    task = CaptionTask(load_config(ROOT / "configs" / "caption_smoke.yaml", ["tracker.name=local", "device=cpu"]))
    return task._load(checkpoint_path(MODELS["captioning"][key]))


def _ngrams(words: list[str], n_max: int = 4) -> Counter:
    return Counter(tuple(words[i:i + n]) for n in range(1, n_max + 1) for i in range(len(words) - n + 1))


@lru_cache(maxsize=3)
def cider_df(split: str) -> tuple[Counter, float]:
    """Document frequency of every n-gram over the references of the whole split (as in CIDEr-D)."""
    df: Counter = Counter()
    refs = data().references(split)
    for image_refs in refs:
        df.update({g for r in image_refs for g in _ngrams(r.split())})
    return df, math.log(float(len(refs)))


def cider_one(hyp: str, refs: list[str], split: str, n_max: int = 4, sigma: float = 6.0) -> float:
    """CIDEr-D of one caption, with the split's document frequencies (same formula as
    ``src.evaluation.caption_metrics.cider_d``)."""
    df, log_n = cider_df(split)

    def vectorize(counts):
        vec, norm, length = [defaultdict(float) for _ in range(n_max)], [0.0] * n_max, 0
        for gram, tf in counts.items():
            n = len(gram) - 1
            vec[n][gram] = float(tf) * (log_n - math.log(max(1.0, df[gram])))
            norm[n] += vec[n][gram] ** 2
            if n == 1:
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    vh, nh, lh = vectorize(_ngrams(hyp.split()))
    total = 0.0
    for ref in refs:
        vr, nr, lr = vectorize(_ngrams(ref.split()))
        for n in range(n_max):
            val = sum(min(w, vr[n][g]) * vr[n][g] for g, w in vh[n].items())
            if nh[n] and nr[n]:
                val /= nh[n] * nr[n]
            total += val * math.exp(-((lh - lr) ** 2) / (2 * sigma ** 2))
    return total / n_max / len(refs) * 10.0


def caption_scores(hyp: str, refs: list[str], split: str) -> dict:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    ref_tokens, hyp_tokens = [r.split() for r in refs], hyp.split()
    smooth = SmoothingFunction().method1
    return {"bleu1": round(sentence_bleu(ref_tokens, hyp_tokens, (1, 0, 0, 0), smoothing_function=smooth), 3),
            "bleu4": round(sentence_bleu(ref_tokens, hyp_tokens, (.25,) * 4, smoothing_function=smooth), 3),
            "rouge_l": round(rouge_l_per_image(hyp, refs), 3),
            "cider": round(cider_one(hyp, refs, split), 3)}


def _attention_overlays(crop: Image.Image, attention: np.ndarray, grid: tuple[int, int]) -> list[str]:
    return [img_url(overlay(crop, row.reshape(grid), 0.5), 150) for row in attention]


def greedy_trace(model, vocab, memory, crop, grid, max_len: int) -> list[dict]:
    tokens = torch.tensor([[SOS_ID]])
    steps = []
    for t in range(max_len):
        logits = model.decoder(memory, tokens)[:, -1]
        probs = logits.float().softmax(dim=-1)[0]
        conf, idx = probs.topk(5)
        chosen = int(idx[0])
        att = getattr(model.decoder, "last_attention", None)
        steps.append({
            "step": t + 1, "input": vocab.itos[int(tokens[0, -1])],
            "top5": [{"word": vocab.itos[int(i)], "p": round(float(c), 4)} for c, i in zip(conf, idx)],
            "chosen": vocab.itos[chosen],
            "attention": None if att is None else img_url(overlay(crop, att[0, -1].numpy().reshape(grid), 0.5), 200),
            "attention_peak": None if att is None else int(att[0, -1].argmax()),
        })
        tokens = torch.cat([tokens, torch.tensor([[chosen]])], dim=1)
        if chosen == EOS_ID:
            break
    return steps


def beam_trace(model, vocab, memory, max_len: int, K: int = 3, alpha: float = 0.7) -> dict:
    """Beam search for one image (same rules as ``CaptionModel._beam``), recording every step."""
    tokens = torch.full((K, 1), SOS_ID, dtype=torch.long)
    mem = memory.repeat(K, 1, 1)
    scores = torch.full((K,), float("-inf"))
    scores[0] = 0.0
    done = torch.zeros(K, dtype=torch.bool)
    lengths = torch.zeros(K)
    history = []
    for t in range(max_len):
        logp = model.decoder(mem, tokens)[:, -1].float().log_softmax(dim=-1)
        V = logp.size(-1)
        finished = torch.full((V,), float("-inf"))
        finished[PAD_ID] = 0.0
        logp = torch.where(done[:, None], finished, logp)
        scores, flat = (scores[:, None] + logp).view(-1).topk(K)
        beam, word = flat // V, flat % V
        tokens = torch.cat([tokens[beam], word[:, None]], dim=1)
        prev_done = done[beam]
        lengths = lengths[beam] + (~prev_done).float()
        done = prev_done | (word == EOS_ID)
        history.append({"step": t + 1, "beams": [
            {"text": vocab.decode(tokens[k, 1:].tolist()), "logp": round(float(scores[k]), 3),
             "normalized": round(float(scores[k] / lengths[k].clamp(min=1) ** alpha), 3),
             "finished": bool(done[k])} for k in range(K)]})
        if done.all():
            break
    normalized = scores / lengths.clamp(min=1) ** alpha
    best = int(normalized.argmax())
    return {"history": history, "best": best, "caption": vocab.decode(tokens[best, 1:].tolist()),
            "ids": [i for i in tokens[best, 1:].tolist() if i not in (PAD_ID,)]}


@lru_cache(maxsize=64)
@torch.no_grad()
def caption(split: str, index: int, key: str) -> dict:
    rec = data().record(split, index)
    steps, crop = geometry_steps(rec["image"])
    with LOCK:
        model, vocab, cfg, _ = captioner(key)
        normalize = cfg.get("data", {}).get("normalize", "imagenet")
        x = build_transforms(False, 224, "none", normalize)(rec["image"]).unsqueeze(0)
        latent = model.encoder.forward_features(x)
        memory = model.encode(x)
        grid = tuple(latent.shape[-2:])
        max_len = vocab.max_len + 1
        greedy = greedy_trace(model, vocab, memory, crop, grid, max_len)
        beam = beam_trace(model, vocab, memory, max_len)
        check = vocab.decode(model.generate(x, max_len, beam_size=3)[0])
        words = [w for w in beam["ids"]]
        cut = words.index(EOS_ID) if EOS_ID in words else len(words)
        beam_ids = words[:cut]
        attention = None
        if getattr(model.decoder, "attention", False) and beam_ids:
            model.decoder(memory, torch.tensor([[SOS_ID, *beam_ids]]))
            att = model.decoder.last_attention[0].numpy()
            attention = [{"word": vocab.itos[i], "image": im}
                         for i, im in zip(beam_ids, _attention_overlays(crop, att[:len(beam_ids)], grid))]
    raw = split_description(rec["description"])
    refs = [clean_caption(c) for c in raw]
    tokenized = []
    for r in refs[:10]:
        ids = vocab.encode(r.split())
        tokenized.append({"words": ["<sos>", *r.split()[:vocab.max_len], "<eos>"], "ids": ids,
                          "unknown": [w for w in r.split()[:vocab.max_len] if w not in vocab.stoi]})
    norms = memory[0].norm(dim=-1).numpy().reshape(grid)
    greedy_text = " ".join(s["chosen"] for s in greedy if s["chosen"] != "<eos>")
    entry = MODELS["captioning"][key]
    return {
        "sample": public(rec), "steps": steps, "model": {"key": key, **entry, "path": None},
        "references": {"raw": raw, "cleaned": refs, "tokenized": tokenized, "vocab_size": len(vocab),
                       "max_len": vocab.max_len},
        "memory": {"shape": list(memory.shape[1:]), "grid": list(grid), "norms": img_url(overlay(crop, norms, 0.5)),
                   "grid_image": img_url(upscale(colormap(norms, "viridis"), 160)),
                   "decoder": type(model.decoder).__name__, "has_attention": bool(getattr(model.decoder, "attention", False))},
        "greedy": {"steps": greedy, "caption": greedy_text, "scores": caption_scores(greedy_text, refs, split)},
        "beam": {**beam, "scores": caption_scores(beam["caption"], refs, split), "matches_cli": check == beam["caption"]},
        "attention": attention,
    }


@lru_cache(maxsize=64)
@torch.no_grad()
def caption_compare(split: str, index: int) -> dict:
    rec = data().record(split, index)
    refs = [clean_caption(c) for c in split_description(rec["description"])]
    rows = []
    for key in available("captioning"):
        with LOCK:
            model, vocab, cfg, _ = captioner(key)
            x = build_transforms(False, 224, "none", cfg.get("data", {}).get("normalize", "imagenet"))(rec["image"])
            text = vocab.decode(model.generate(x[None], vocab.max_len + 1, beam_size=3)[0])
        rows.append({"key": key, **MODELS["captioning"][key], "path": None, "caption": text,
                     "scores": caption_scores(text, refs, split)})
    return {"sample": public(rec), "rows": rows}


# ================================================================== saved results

def results() -> dict:
    def read_csv(path):
        with open(ROOT / path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    out = json.loads((Path(__file__).with_name("results_static.json")).read_text(encoding="utf-8"))
    out["captioning"] = read_csv("reports/captioning/comparison.csv")
    out["colorization_runs"] = read_csv("reports/colorization/final_test/comparison.csv")
    out["tuning"] = json.loads((ROOT / "reports/tuning/tuning_comparison.json").read_text(encoding="utf-8"))
    out["tuning_trials"] = read_csv("reports/tuning/tuning_trials.csv")
    return out
