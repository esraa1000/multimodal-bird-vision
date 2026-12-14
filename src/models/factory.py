
"""Build models from the model section of a config."""

from __future__ import annotations

import copy

import torch

from src.models.base import Classifier, Encoder
from src.models.transfer_classifier import TransferClassifier
from src.registry import MODELS
from src.utils.paths import resolve_path


def build_classifier(model_cfg: dict):
    if (model_cfg.get("freeze_backbone", False)
            and (model_cfg.get("params") or {}).get("trainable_stages") is not None):
        raise ValueError("Set freeze_backbone=false when selecting trainable_stages")
    encoder = MODELS.build(
        model_cfg["name"],
        **dict(model_cfg.get("params") or {}),
    )

    num_classes = int(model_cfg["num_classes"])
    head_type = model_cfg.get("head_type", "linear")

    if head_type == "mlp":
        model = TransferClassifier(
            encoder=encoder,
            num_classes=num_classes,
            hidden_dim=int(model_cfg.get("head_hidden_dim", 512)),
            dropout=float(model_cfg.get("head_dropout", 0.4)),
        )
    elif head_type == "linear":
        model = Classifier(
            encoder,
            num_classes,
            float(model_cfg.get("dropout", 0.0)),
        )
    else:
        raise ValueError(f"Unknown classification head: {head_type}")

    if model_cfg.get("freeze_backbone", False):
        model.freeze_encoder()

    return model


def build_colorizer(model_cfg: dict, encoder, normalize: str):
    return MODELS.build(model_cfg["name"], encoder, normalize=normalize,
                        freeze_encoder=model_cfg.get("freeze_encoder", True),
                        decoder_width=int(model_cfg.get("decoder_width", 128)),
                        trainable_encoder_stages=model_cfg.get("trainable_encoder_stages"))


def load_encoder(encoder_cfg: dict) -> tuple[Encoder, dict, dict]:
    """Return an encoder, its reloadable architecture and its original preprocessing."""
    encoder_cfg = dict(encoder_cfg or {})
    path = encoder_cfg.get("checkpoint")
    if path:
        state = torch.load(resolve_path(path), map_location="cpu", weights_only=False)  # trusted file
        model_cfg = copy.deepcopy(state["config"]["model"])
        model_cfg["freeze_backbone"] = False
        if "pretrained" in (model_cfg.get("params") or {}):
            model_cfg["params"]["pretrained"] = False
        classifier = build_classifier(model_cfg)
        classifier.load_state_dict(state["model_state"])
        arch = {"name": model_cfg["name"], "params": dict(model_cfg.get("params") or {})}
        data = dict(state["config"].get("data") or {})
        return classifier.encoder, arch, data

    name = encoder_cfg.get("name", "timm_encoder")
    params = dict(encoder_cfg.get("params") or {})
    encoder = MODELS.build(name, **params)
    arch = {"name": name, "params": {**params, **({"pretrained": False} if "pretrained" in params else {})}}
    return encoder, arch, {}
