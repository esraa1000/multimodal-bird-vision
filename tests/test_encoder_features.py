"""Encoder.forward_multiscale: skips and latent for U-Net decoders and captioning."""

import pytest
import torch

from src.models.base import Classifier, Encoder
from src.models.scratch_cnn import ScratchCNN
from src.models.timm_encoder import TimmEncoder
from src.models.vgg_cnn import VGGCNN

IMG = 64   # small enough for CPU tests; every stride below divides it


def make_encoders():
    """Name -> a fresh randomly initialised encoder (no pretrained download)."""
    torch.manual_seed(0)
    return {
        "scratch_plain": ScratchCNN(depth=4, width=8, residual=False),
        "scratch_residual": ScratchCNN(depth=4, width=8, residual=True),
        "scratch_shallow": ScratchCNN(depth=2, width=8),
        "vgg": VGGCNN(width=8),
        "efficientnet_b0": TimmEncoder("efficientnet_b0", pretrained=False),
        "resnet18": TimmEncoder("resnet18", pretrained=False),
    }


@pytest.fixture(scope="module")
def encoders():
    return {name: enc.eval() for name, enc in make_encoders().items()}


@pytest.fixture
def image():
    torch.manual_seed(1)
    return torch.randn(2, 3, IMG, IMG)


@pytest.mark.parametrize("name", list(make_encoders()))
def test_declared_channels_and_strides_match_real_tensors(encoders, image, name):
    enc = encoders[name]
    with torch.no_grad():
        skips, latent = enc.forward_multiscale(image)
    assert len(skips) == len(enc.skip_channels) == len(enc.skip_strides)
    for skip, channels, stride in zip(skips, enc.skip_channels, enc.skip_strides):
        assert skip.shape == (2, channels, IMG // stride, IMG // stride)
    # the latent is the deepest map: smaller than every skip, out_dim channels
    assert latent.shape[1] == enc.out_dim
    assert all(latent.shape[2] < skip.shape[2] for skip in skips)
    # skips go from high to low resolution
    assert [s.shape[2] for s in skips] == sorted((s.shape[2] for s in skips), reverse=True)


@pytest.mark.parametrize("name", list(make_encoders()))
def test_latent_and_pooled_vector_match_the_existing_api(encoders, image, name):
    enc = encoders[name]
    with torch.no_grad():
        _, latent = enc.forward_multiscale(image)
        assert torch.allclose(latent, enc.forward_features(image), atol=1e-5)
        assert torch.allclose(latent.mean(dim=(2, 3)), enc(image), atol=1e-5)


def test_expected_shapes_at_224_for_the_selected_encoders():
    """The shapes the decoder owners rely on (224 x 224 input)."""
    x = torch.zeros(1, 3, 224, 224)
    cases = [
        (ScratchCNN(depth=4, width=64, residual=True), [64, 128, 256], [2, 4, 8], 512, 14),
        (TimmEncoder("efficientnet_b0", pretrained=False), [16, 24, 40, 112], [2, 4, 8, 16], 1280, 7),
    ]
    for enc, channels, strides, out_dim, size in cases:
        enc.eval()
        with torch.no_grad():
            skips, latent = enc.forward_multiscale(x)
        assert enc.skip_channels == channels and enc.skip_strides == strides
        assert [s.shape[2] for s in skips] == [224 // s for s in strides]
        assert latent.shape == (1, out_dim, size, size)


def test_the_new_method_adds_no_parameters_or_state_keys(encoders):
    for name, enc in encoders.items():
        for key in enc.state_dict():
            assert "skip" not in key and "multiscale" not in key, (name, key)


def test_gradients_reach_the_first_layer_through_a_skip():
    torch.manual_seed(2)
    enc = ScratchCNN(depth=3, width=8)
    skips, _ = enc.forward_multiscale(torch.randn(2, 3, IMG, IMG))
    skips[0].mean().backward()
    grad = enc.stem[0].weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_a_frozen_encoder_keeps_its_batchnorm_statistics():
    enc = ScratchCNN(depth=3, width=8)
    model = Classifier(enc, num_classes=4)
    model.freeze_encoder()
    model.train()   # Classifier.train puts a frozen encoder back in eval mode
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    with torch.no_grad():
        enc.forward_multiscale(torch.randn(2, 3, IMG, IMG))
    assert all(torch.equal(before[k], v) for k, v in enc.state_dict().items())


def test_an_encoder_without_skips_raises_a_clear_error():
    class Tiny(Encoder):
        out_dim = 1

        def forward_features(self, x):
            return x

    with pytest.raises(NotImplementedError, match="forward_multiscale"):
        Tiny().forward_multiscale(torch.zeros(1, 1, 4, 4))
