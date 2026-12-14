"""Regression checks for real CLI wiring and the perceptual gradient path."""

import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.cli import main
from src.data.colorization import lab_to_rgb, rgb_to_lab_tensors
from src.models.factory import build_classifier
from src.training.color_loss import ColorLoss, lab_to_rgb_tensor
from src.utils.checkpoint import save_checkpoint
from src.utils.paths import PROJECT_ROOT


def test_weighted_l1_gives_vivid_pixels_more_influence():
    target = torch.tensor([[[[0.0, 0.6]], [[0.0, 0.0]]]])
    prediction = (target + 0.25).requires_grad_()
    loss, parts = ColorLoss(color_weighted_l1=True)(torch.zeros(1, 1, 1, 2), prediction, target)
    gradient, = torch.autograd.grad(loss, prediction)
    assert loss.item() == pytest.approx(0.25)
    assert parts["l1_ab"].item() == pytest.approx(0.25)
    torch.testing.assert_close(gradient[..., 1], 2 * gradient[..., 0])


def test_perceptual_loss_matches_lab_conversion_and_backpropagates(monkeypatch):
    # A small deterministic feature extractor keeps tests independent of model downloads.
    import torchvision.models

    feature_model = nn.Module()
    feature_model.features = nn.Sequential(nn.AvgPool2d(2))
    monkeypatch.setattr(torchvision.models, "squeezenet1_1", lambda **kw: feature_model)
    rgb = np.random.default_rng(3).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    lightness, ab = (t.unsqueeze(0) for t in rgb_to_lab_tensors(Image.fromarray(rgb)))
    assert torch.allclose(lab_to_rgb_tensor(lightness, ab), lab_to_rgb(lightness, ab), atol=3e-5)
    prediction = torch.zeros_like(ab, requires_grad=True)
    l1, _ = ColorLoss()(lightness, prediction, ab)
    mixed, terms = ColorLoss(0.1)(lightness, prediction, ab)
    grad_l1, = torch.autograd.grad(l1, prediction)
    grad_mixed, = torch.autograd.grad(mixed, prediction)
    assert terms["perceptual"] > 0 and torch.isfinite(grad_mixed).all()
    assert not torch.allclose(grad_l1, grad_mixed)


@pytest.mark.parametrize("backbone", ["scratch", "efficientnet"])
def test_colorization_cli(fake_cub, backbone):
    config = str(PROJECT_ROOT / "configs" / f"color_{'scratch' if backbone == 'scratch' else 'transfer'}.yaml")
    if backbone == "scratch":
        model_cfg = {"name": "scratch_cnn", "params": {"depth": 3, "width": 8}}
    else:
        model_cfg = {"name": "timm_encoder", "params": {"backbone": "efficientnet_b0", "pretrained": False}}
    model_cfg["num_classes"] = 200
    encoder_ckpt = save_checkpoint(fake_cub.root / "classifier.pt", build_classifier(model_cfg),
                                   config={"model": model_cfg, "data": {"img_size": 32}})
    before = torch.load(encoder_ckpt, weights_only=False)["model_state"]
    outputs = fake_cub.root / "outputs"
    overrides = [*fake_cub.overrides, "run_name=color_test", "train.epochs=1", "train.max_batches=1",
                 f"model.encoder.checkpoint={encoder_ckpt}", "model.decoder_width=16",
                 "device=cpu", "train.warmup_epochs=0", "data.eval_num_workers=0"]
    main(["train", "--config", config, *overrides])
    (run,) = outputs.glob("color_test_2*")
    best = run / "best.pt"
    state = torch.load(best, weights_only=False)
    assert state["metrics"]["val/psnr"] > 0 and (run / "validation_examples.png").is_file()
    for key, value in before.items():
        if key.startswith("encoder."):
            assert torch.equal(value, state["model_state"][key])

    # Evaluation and resumed training use the saved encoder architecture and weights.
    encoder_ckpt.unlink()
    main(["train", "--config", config, "--resume", str(run / "last.pt"), *overrides, "train.epochs=2"])
    resumed = next(p for p in outputs.glob("color_test_2*") if p != run)
    assert torch.load(resumed / "last.pt", weights_only=False)["epoch"] == 2
    main(["evaluate", "--config", config, "--ckpt", str(best), "--split", "test", *overrides])
    (evaluation,) = outputs.glob("color_test_eval-test_*")
    metrics = json.loads((evaluation / "metrics.json").read_text())
    assert metrics["num_images"] == 12 and all(np.isfinite(metrics[key]) for key in ("psnr", "mae", "ssim"))
    with (evaluation / "per_image.csv").open(encoding="utf-8") as fp:
        assert len(list(csv.DictReader(fp))) == 12
    main(["predict", "--config", config, "--ckpt", str(best), "--image", str(fake_cub.image),
          "--output-dir", str(outputs), *overrides])
    (prediction,) = outputs.glob("colorized_*/colorized.png")
    with Image.open(prediction) as image:
        assert image.size == (32, 32) and image.mode == "RGB"
