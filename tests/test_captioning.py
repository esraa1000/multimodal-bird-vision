"""Captioning: decoders, generation, metrics, and the train/evaluate/predict CLI on a fake CUB."""

import csv
import json
import math
from pathlib import Path

import pytest
import torch

from src.cli import main
from src.evaluation.caption_metrics import bleu_scores, caption_metrics, cider_d, rouge_l, rouge_l_per_image
from src.models import build_classifier
from src.models.caption import (EOS_ID, PAD_ID, SOS_ID, CaptionModel, LSTMDecoder, TransformerCaptionDecoder,
                                build_caption_model, caption_loss, load_encoder)
from src.models.scratch_cnn import ScratchCNN
from src.utils.checkpoint import save_checkpoint

from tests.test_caption_data import caption_cub  # noqa: F401  (fixture)

V, C, N = 20, 16, 6


def decoders():
    return {
        "lstm": LSTMDecoder(V, C, embed_dim=8, hidden_dim=12, attention=False, dropout=0.0),
        "lstm_attention": LSTMDecoder(V, C, embed_dim=8, hidden_dim=12, attention=True, attn_dim=8, dropout=0.0),
        "transformer": TransformerCaptionDecoder(V, C, num_positions=N, d_model=16, num_heads=2, num_layers=2,
                                                 ff_dim=32, dropout=0.0, max_len=16),
    }


def tiny_model(decoder="lstm_attention"):
    encoder = ScratchCNN(depth=2, width=8)
    params = {"lstm_attention": {"embed_dim": 8, "hidden_dim": 12, "attention": True, "attn_dim": 8},
              "transformer": {"d_model": 16, "num_heads": 2, "num_layers": 1, "ff_dim": 32, "max_len": 40}}[decoder]
    name = "transformer_decoder" if decoder == "transformer" else "lstm_decoder"
    return build_caption_model({"decoder": {"name": name, "params": params}}, V, img_size=32, encoder=encoder)


# ---------------------------------------------------------------------------- decoders

@pytest.mark.parametrize("name", ["lstm", "lstm_attention", "transformer"])
def test_decoder_gives_one_distribution_per_input_token(name):
    dec = decoders()[name].eval()
    logits = dec(torch.randn(3, N, C), torch.randint(4, V, (3, 7)))
    assert logits.shape == (3, 7, V)


@pytest.mark.parametrize("name", ["lstm", "lstm_attention", "transformer"])
def test_decoder_is_causal_so_a_word_never_sees_the_future(name):
    torch.manual_seed(0)
    dec = decoders()[name].eval()
    memory, tokens = torch.randn(2, N, C), torch.randint(4, V, (2, 8))
    changed = tokens.clone()
    changed[:, 5:] = torch.randint(4, V, (2, 3))
    with torch.no_grad():
        a, b = dec(memory, tokens), dec(memory, changed)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-5)
    assert not torch.allclose(a[:, 5:], b[:, 5:])


def test_attention_weights_are_a_distribution_over_image_positions():
    dec = decoders()["lstm_attention"].eval()
    dec(torch.randn(2, N, C), torch.randint(4, V, (2, 5)))
    assert dec.last_attention.shape == (2, 5, N)
    assert torch.allclose(dec.last_attention.sum(-1), torch.ones(2, 5), atol=1e-5)


def test_loss_ignores_padding():
    logits = torch.randn(2, 4, V)
    targets = torch.tensor([[5, 6, EOS_ID, PAD_ID], [7, EOS_ID, PAD_ID, PAD_ID]])
    changed = logits.clone()
    changed[0, 3] += 100.0       # a padded position: must not change the loss
    changed[1, 2:] -= 100.0
    assert torch.allclose(caption_loss(logits, targets), caption_loss(changed, targets))


# ------------------------------------------------------------------------- the model

def test_encoder_is_frozen_and_stays_in_eval_mode():
    model = tiny_model()
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())
    model.train()
    assert model.decoder.training and not model.encoder.training


@pytest.mark.parametrize("decoder", ["lstm_attention", "transformer"])
def test_generation_returns_valid_ids_without_special_tokens(decoder):
    torch.manual_seed(0)
    model = tiny_model(decoder)
    images = torch.randn(3, 3, 32, 32)
    for beam in (1, 3):
        captions = model.generate(images, max_len=10, beam_size=beam)
        assert len(captions) == 3
        for ids in captions:
            assert len(ids) <= 10
            assert all(0 <= i < V and i not in (PAD_ID, SOS_ID, EOS_ID) for i in ids)


class ScriptedDecoder(LSTMDecoder):
    """Fixed next-word probabilities, to check the search itself.

    After <sos>: word 5 (p=0.5) or word 6 (p=0.4). After 5: <eos> or 7 with p=0.5 each.
    After 6: <eos> with p=0.9. Greedy picks 5 -> p(5 eos) = 0.25; the best caption is 6 eos (0.36).
    """

    def forward(self, memory, tokens):
        table = {SOS_ID: {5: 0.5, 6: 0.4, 8: 0.1}, 5: {EOS_ID: 0.5, 7: 0.5}, 6: {EOS_ID: 0.9, 8: 0.1},
                 7: {EOS_ID: 1.0}, 8: {EOS_ID: 1.0}}
        out = torch.full((*tokens.shape, V), -30.0)
        for b in range(tokens.size(0)):
            for t in range(tokens.size(1)):
                for word, p in table.get(int(tokens[b, t]), {EOS_ID: 1.0}).items():
                    out[b, t, word] = math.log(p)
        return out


def test_beam_search_finds_the_more_likely_caption_that_greedy_misses():
    model = CaptionModel(ScratchCNN(depth=2, width=8), ScriptedDecoder(V, 16))
    images = torch.randn(2, 3, 32, 32)
    assert model.generate(images, max_len=5, beam_size=1) == [[5], [5]]
    assert model.generate(images, max_len=5, beam_size=2, length_penalty=0.0) == [[6], [6]]


# --------------------------------------------------------------------------- metrics

def test_a_caption_equal_to_a_reference_gets_full_bleu_and_rouge():
    refs = [["a small red bird with black wings", "a red bird"]]
    hyp = ["a small red bird with black wings"]
    assert bleu_scores(hyp, refs)["bleu4"] == pytest.approx(1.0)
    assert rouge_l(hyp, refs)[0] == pytest.approx(1.0)


def test_rouge_l_matches_a_hand_computed_value():
    # LCS("a b c d", "a c e") = 2 -> P = 2/4, R = 2/3, F = (1 + 1.2^2) P R / (R + 1.2^2 P)
    p, r = 0.5, 2 / 3
    expected = (1 + 1.44) * p * r / (r + 1.44 * p)
    assert rouge_l_per_image("a b c d", ["a c e"]) == pytest.approx(expected)
    assert rouge_l_per_image("", ["a c e"]) == 0.0


def test_cider_rewards_specific_ngrams_and_ignores_shared_ones():
    refs = [["red crown black wings"], ["blue tail white belly"]]
    # Each caption matches its own image's reference exactly, and every 1..4-gram is unique: 10.
    score, _ = cider_d(["red crown black wings", "blue tail white belly"], refs)
    assert score == pytest.approx(10.0)
    # A 2-word caption has no 3- or 4-grams, so only 2 of the 4 n-gram orders score: 5.
    score, _ = cider_d(["red crown", "blue tail"], [["red crown"], ["blue tail"]])
    assert score == pytest.approx(5.0)
    # Words that appear in every image's references get IDF weight log(2/2) = 0: no credit.
    shared = [["this bird red"], ["this bird blue"]]
    _, per_image = cider_d(["this bird", "this bird"], shared)
    assert per_image == [pytest.approx(0.0), pytest.approx(0.0)]


def test_caption_metrics_has_every_score():
    scores = caption_metrics(["a red bird", "a blue bird"], [["a red bird"], ["a blue small bird"]])
    assert set(scores) == {"bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider", "mean_length",
                           "distinct_words"}
    with pytest.raises(ValueError):
        caption_metrics(["a"], [])


# ----------------------------------------------------------------------- the encoder

def test_encoder_loads_from_a_milestone1_classifier_checkpoint(tmp_path):
    model_cfg = {"name": "scratch_cnn", "num_classes": 4, "params": {"depth": 2, "width": 8}}
    classifier = build_classifier(model_cfg)
    path = save_checkpoint(tmp_path / "cls.pt", classifier,
                           config={"model": model_cfg, "data": {"img_size": 32, "normalize": "dataset"}})
    encoder, arch, data = load_encoder({"checkpoint": str(path)})
    assert data == {"img_size": 32, "normalize": "dataset"}
    assert arch == {"name": "scratch_cnn", "params": {"depth": 2, "width": 8}}
    for a, b in zip(encoder.state_dict().values(), classifier.encoder.state_dict().values()):
        assert torch.equal(a, b)


# -------------------------------------------------------------------- end to end (CLI)

def last_json(out: str) -> dict:
    """The CLI prints progress lines, then the result as indented JSON starting on its own line."""
    start = out.rfind("\n{") + 1
    return json.loads(out[start:])


@pytest.mark.parametrize("config", ["configs/caption_lstm_attention.yaml", "configs/caption_transformer.yaml"])
def test_train_evaluate_predict_from_the_cli(caption_cub, config, capsys):  # noqa: F811
    overrides = caption_cub.overrides + ["model.encoder.params.pretrained=false", "train.epochs=2",
                                         "train.warmup_epochs=0", "eval.beam_size=2"]
    main(["train", "--config", config, *overrides])
    result = last_json(capsys.readouterr().out)
    best = result["checkpoint"]
    assert result["best/epoch"] in (1, 2)

    main(["evaluate", "--config", config, "--ckpt", best, "--split", "test", *overrides])
    metrics = last_json(capsys.readouterr().out)
    assert 0.0 <= metrics["test/bleu4"] <= 1.0 and metrics["test/cider"] >= 0.0
    out_dirs = sorted((caption_cub.root.parent / "outputs").glob("*_eval-test_*"))
    run_dir = out_dirs[-1]
    with open(run_dir / "captions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12 and {"file_name", "generated", "cider"} <= set(rows[0])
    assert (run_dir / "examples_best.png").is_file() and (run_dir / "examples_worst.png").is_file()

    image = next((caption_cub.root.parent).glob("bird.jpg"))
    main(["predict", "--config", config, "--ckpt", best, "--image", str(image), "--beam-size", "2", *overrides])
    pred = last_json(capsys.readouterr().out)
    assert pred["beam_size"] == 2 and isinstance(pred["caption"], str)

    attention_args = ["predict", "--config", config, "--ckpt", best, "--image", str(image), "--attention",
                      "--output-dir", str(caption_cub.root.parent / "attention"), *overrides]
    if "attention" in config:
        main(attention_args)
        pred = last_json(capsys.readouterr().out)
        assert pred["caption"] == "" or Path(pred["attention_map"]).is_file()
    else:
        with pytest.raises(ValueError, match="attention"):
            main(attention_args)


# ------------------------------------------------------------ cached features / all captions

def provider_setup(caption_cub, *extra):  # noqa: F811
    from src.config import load_config
    from src.data import build_caption_dataloaders
    cfg = load_config("configs/caption_lstm_attention.yaml",
                      caption_cub.overrides + ["model.encoder.params.pretrained=false", "train.progress=false",
                                               *extra])
    model = tiny_model()
    return cfg, model, build_caption_dataloaders(cfg)


def test_cached_batches_cover_every_caption_and_match_the_encoder(caption_cub):  # noqa: F811
    from src.training.caption_batches import CachedCaptionBatches, OnTheFlyCaptionBatches, build_caption_batches
    cfg, model, loaders = provider_setup(caption_cub)
    cached = build_caption_batches(model, loaders, cfg, torch.device("cpu"))
    assert isinstance(cached, CachedCaptionBatches)
    n_images = len(loaders["train"].dataset)

    rows = [cap for _, caps in cached.train_batches(1) for cap in caps]
    assert len(rows) == 10 * n_images          # every caption of every image, once per epoch
    assert all(int(r[0]) == SOS_ID for r in rows)
    assert cached.num_train_batches() == -(-10 * n_images // cfg.data.batch_size)

    # The cached features of the validation images are what the encoder gives (fp16 rounding).
    fly = OnTheFlyCaptionBatches(model, loaders, torch.device("cpu"))
    (m_cached, refs_a, names_a), (m_fly, refs_b, names_b) = next(cached.val_ref_batches()), next(fly.val_ref_batches())
    assert names_a == names_b and refs_a == refs_b
    assert torch.allclose(m_cached.float(), m_fly, atol=1e-2, rtol=1e-2)
    (_, cap_a), (_, cap_b) = next(cached.val_batches()), next(fly.val_batches())
    assert torch.equal(cap_a, cap_b)          # validation loss uses the same first captions

    # Shuffling is reproducible per epoch and differs between epochs.
    first = [c.tolist() for _, c in cached.train_batches(1)]
    assert first == [c.tolist() for _, c in cached.train_batches(1)]
    assert first != [c.tolist() for _, c in cached.train_batches(2)]


def test_one_caption_per_image_and_augmentation_fall_back_correctly(caption_cub):  # noqa: F811
    from src.training.caption_batches import OnTheFlyCaptionBatches, build_caption_batches
    cfg, model, loaders = provider_setup(caption_cub, "data.all_captions=false")
    one = build_caption_batches(model, loaders, cfg, torch.device("cpu"))
    assert sum(len(c) for _, c in one.train_batches(1)) == len(loaders["train"].dataset)

    cfg, model, loaders = provider_setup(caption_cub, "data.augment=light")
    assert isinstance(build_caption_batches(model, loaders, cfg, torch.device("cpu")), OnTheFlyCaptionBatches)


def test_training_on_the_fly_still_works_end_to_end(caption_cub, capsys):  # noqa: F811
    overrides = caption_cub.overrides + ["model.encoder.params.pretrained=false", "train.epochs=1",
                                         "train.warmup_epochs=0", "data.cache_features=false"]
    main(["train", "--config", "configs/caption_lstm_attention.yaml", *overrides])
    assert last_json(capsys.readouterr().out)["epochs_trained"] == 1
