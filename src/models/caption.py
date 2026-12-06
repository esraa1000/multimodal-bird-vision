"""Task 2.2 models: a frozen visual encoder + an autoregressive caption decoder.

    model = build_caption_model(cfg.model, vocab_size=len(vocab), img_size=224)
    logits = model(images, captions[:, :-1])          # (B, T, V), teacher forcing
    ids = model.generate(images, max_len=34, beam_size=3)   # list of B id lists

The encoder's last feature map ``(B, C, h, w)`` is flattened into ``h * w`` "memory" vectors
(49 for EfficientNet-B0, 196 for the scratch CNN at 224 x 224). Every decoder reads this memory:

* ``lstm_decoder`` with ``attention: false``: Show and Tell. The mean of the memory sets the
  LSTM's first hidden and cell state; the image is not looked at again.
* ``lstm_decoder`` with ``attention: true``: Show, Attend and Tell. At every word the LSTM
  attends over the 49/196 positions (additive attention with a gate).
* ``transformer_decoder``: masked self-attention over the words written so far plus
  cross-attention over the memory.

All decoders share one interface, ``decoder(memory, tokens) -> logits``, so greedy and beam
search are written once in :class:`CaptionModel` and work with any decoder.

The encoder is always frozen (``requires_grad=False`` and kept in ``eval()`` so its BatchNorm
statistics do not change); only the decoder is trained.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F

from src.models.base import Encoder
from src.models.factory import build_classifier
from src.registry import MODELS
from src.utils.paths import resolve_path

PAD_ID, SOS_ID, EOS_ID = 0, 1, 2   # same ids as src.data.captions.Vocabulary


# ------------------------------------------------------------------------------ decoders

class CaptionDecoder(nn.Module, ABC):
    """``memory (B, N, C)`` + ``tokens (B, T)`` -> next-word ``logits (B, T, V)``.

    ``logits[:, t]`` may only depend on ``tokens[:, : t + 1]`` (causal), so the same call
    serves teacher-forced training and step-by-step generation.
    """

    @abstractmethod
    def forward(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        ...


class AdditiveAttention(nn.Module):
    """Bahdanau attention: ``score_i = w^T tanh(W_m m_i + W_h h)``, softmax over positions."""

    def __init__(self, memory_dim: int, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.memory_proj = nn.Linear(memory_dim, attn_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1)

    def forward(self, memory: torch.Tensor, projected_memory: torch.Tensor, h: torch.Tensor):
        scores = self.score(torch.tanh(projected_memory + self.hidden_proj(h)[:, None])).squeeze(-1)
        alpha = scores.softmax(dim=1)                        # (B, N), sums to 1
        context = (alpha[:, :, None] * memory).sum(dim=1)    # (B, C)
        return context, alpha


@MODELS.register("lstm_decoder")
class LSTMDecoder(CaptionDecoder):
    """LSTM language model conditioned on the image (Show and Tell / Show, Attend and Tell).

    Args:
        memory_dim: channels of the encoder memory (1280 EfficientNet-B0, 512 scratch CNN).
        attention: attend over the memory at every step (needs a spatial memory).
    """

    def __init__(self, vocab_size: int, memory_dim: int, embed_dim: int = 256, hidden_dim: int = 512,
                 attention: bool = True, attn_dim: int = 256, dropout: float = 0.5, **_):
        super().__init__()
        self.attention = bool(attention)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.init_h = nn.Linear(memory_dim, hidden_dim)
        self.init_c = nn.Linear(memory_dim, hidden_dim)
        if self.attention:
            self.attend = AdditiveAttention(memory_dim, hidden_dim, attn_dim)
            self.gate = nn.Linear(hidden_dim, memory_dim)    # how much of the image to use now
            self.cell = nn.LSTMCell(embed_dim + memory_dim, hidden_dim)
        else:
            self.cell = nn.LSTMCell(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)
        self.last_attention: torch.Tensor | None = None      # (B, T, N), for figures

    def forward(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        mean = memory.mean(dim=1)
        h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))
        embedded = self.dropout(self.embed(tokens))           # (B, T, E)
        projected = self.attend.memory_proj(memory) if self.attention else None

        outputs, alphas = [], []
        for t in range(tokens.size(1)):
            x = embedded[:, t]
            if self.attention:
                context, alpha = self.attend(memory, projected, h)
                x = torch.cat([x, torch.sigmoid(self.gate(h)) * context], dim=1)
                alphas.append(alpha)
            h, c = self.cell(x, (h, c))
            outputs.append(h)
        self.last_attention = torch.stack(alphas, dim=1).detach() if alphas else None
        return self.out(self.dropout(torch.stack(outputs, dim=1)))


@MODELS.register("transformer_decoder")
class TransformerCaptionDecoder(CaptionDecoder):
    """Transformer decoder: masked self-attention over the words + cross-attention over the image.

    Args:
        num_positions: number of memory vectors (h * w); each gets a learned position embedding.
        max_len: longest token sequence (with ``<sos>``) the word position table supports.
    """

    def __init__(self, vocab_size: int, memory_dim: int, num_positions: int, d_model: int = 512,
                 num_heads: int = 8, num_layers: int = 3, ff_dim: int = 2048, dropout: float = 0.1,
                 max_len: int = 64, **_):
        super().__init__()
        self.d_model, self.max_len = d_model, max_len
        self.memory_proj = nn.Sequential(nn.Linear(memory_dim, d_model), nn.LayerNorm(d_model))
        self.memory_pos = nn.Parameter(torch.zeros(1, num_positions, d_model))
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.word_pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.memory_pos, std=0.02)
        nn.init.normal_(self.word_pos, std=0.02)
        layer = nn.TransformerDecoderLayer(d_model, num_heads, ff_dim, dropout,
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        T = tokens.size(1)
        if T > self.max_len:
            raise ValueError(f"Sequence of {T} tokens is longer than max_len={self.max_len}")
        mem = self.memory_proj(memory) + self.memory_pos
        x = self.dropout(self.embed(tokens) * math.sqrt(self.d_model) + self.word_pos[:, :T])
        # True = may not attend (a future word); boolean like the padding mask.
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        x = self.layers(x, mem, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD_ID,
                        tgt_is_causal=True)
        return self.out(x)


# ----------------------------------------------------------------------- encoder + decoder

class CaptionModel(nn.Module):
    """Frozen encoder -> memory ``(B, h*w, C)`` -> decoder -> word logits."""

    def __init__(self, encoder: Encoder, decoder: CaptionDecoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.encoder.requires_grad_(False)

    def train(self, mode: bool = True) -> "CaptionModel":
        super().train(mode)
        self.encoder.eval()        # frozen: BatchNorm statistics and dropout stay as trained
        return self

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latent = self.encoder.forward_features(images)        # (B, C, h, w)
        return latent.flatten(2).transpose(1, 2).float()          # (B, h*w, C)

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(images), tokens)

    # ------------------------------------------------------------------ generation

    @torch.no_grad()
    def generate(self, images: torch.Tensor, max_len: int = 34, beam_size: int = 1,
                 length_penalty: float = 0.7) -> list[list[int]]:
        """Write one caption per image, word by word; returns ids without ``<sos>``/``<eos>``.

        ``beam_size=1`` is greedy decoding (take the most likely word each step). Larger beams
        keep the ``beam_size`` best partial captions; the final pick maximizes
        ``log p(caption) / length ** length_penalty`` (0 = raw probability, which prefers
        short captions).
        """
        return self.generate_from_memory(self.encode(images), max_len, beam_size, length_penalty)

    @torch.no_grad()
    def generate_from_memory(self, memory: torch.Tensor, max_len: int = 34, beam_size: int = 1,
                             length_penalty: float = 0.7) -> list[list[int]]:
        """Same as :meth:`generate`, from encoder features already computed (``(B, h*w, C)``)."""
        memory = memory.float()
        was_training = self.training
        self.eval()
        try:
            if beam_size <= 1:
                return self._greedy(memory, max_len)
            return self._beam(memory, max_len, beam_size, length_penalty)
        finally:
            self.train(was_training)

    def _greedy(self, memory: torch.Tensor, max_len: int) -> list[list[int]]:
        B = memory.size(0)
        tokens = torch.full((B, 1), SOS_ID, dtype=torch.long, device=memory.device)
        done = torch.zeros(B, dtype=torch.bool, device=memory.device)
        for _ in range(max_len):
            next_id = self.decoder(memory, tokens)[:, -1].argmax(dim=-1)
            next_id = next_id.masked_fill(done, PAD_ID)
            tokens = torch.cat([tokens, next_id[:, None]], dim=1)
            done |= next_id == EOS_ID
            if done.all():
                break
        return [_strip(row) for row in tokens[:, 1:].tolist()]

    def _beam(self, memory: torch.Tensor, max_len: int, K: int, alpha: float) -> list[list[int]]:
        B, device = memory.size(0), memory.device
        memory = memory.repeat_interleave(K, dim=0)                        # (B*K, N, C)
        tokens = torch.full((B * K, 1), SOS_ID, dtype=torch.long, device=device)
        scores = torch.full((B, K), float("-inf"), device=device)
        scores[:, 0] = 0.0                     # all beams start identical: keep only one at first
        done = torch.zeros(B, K, dtype=torch.bool, device=device)
        lengths = torch.zeros(B, K, device=device)

        for _ in range(max_len):
            logp = self.decoder(memory, tokens)[:, -1].float().log_softmax(dim=-1)
            V = logp.size(-1)
            logp = logp.view(B, K, V)
            # A finished beam can only continue with <pad>, at no cost, so it keeps its score.
            finished_row = torch.full((V,), float("-inf"), device=device)
            finished_row[PAD_ID] = 0.0
            logp = torch.where(done[:, :, None], finished_row, logp)

            candidates = (scores[:, :, None] + logp).view(B, K * V)
            scores, flat = candidates.topk(K, dim=1)
            beam, word = flat // V, flat % V
            rows = (beam + torch.arange(B, device=device)[:, None] * K).view(-1)
            tokens = torch.cat([tokens[rows], word.view(-1, 1)], dim=1)
            prev_done = done.gather(1, beam)
            lengths = lengths.gather(1, beam) + (~prev_done).float()
            done = prev_done | (word == EOS_ID)
            if done.all():
                break

        normalized = scores / lengths.clamp(min=1) ** alpha
        best = normalized.argmax(dim=1)
        rows = best + torch.arange(B, device=device) * K
        return [_strip(row) for row in tokens[rows, 1:].tolist()]


def _strip(ids: list[int]) -> list[int]:
    """Cut at the first ``<eos>`` and drop padding."""
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i != PAD_ID:
            out.append(i)
    return out


# ---------------------------------------------------------------------------------- building

def load_encoder(encoder_cfg: dict) -> tuple[Encoder, dict, dict]:
    """Build the visual encoder described by ``model.encoder``.

    * ``checkpoint: path`` - the encoder of a Milestone 1 classifier checkpoint.
    * otherwise ``name`` + ``params`` - a fresh encoder from the registry (e.g. timm with
      ImageNet weights; EfficientNet-B0 was frozen in Milestone 1, so these are the same weights).

    Returns ``(encoder, arch, data)``: ``arch`` rebuilds the same architecture without
    downloading or reading the source checkpoint (stored in caption checkpoints), ``data`` is
    the preprocessing the encoder was trained with (``{}`` if unknown).
    """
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


def build_caption_model(model_cfg: dict, vocab_size: int, img_size: int = 224,
                        encoder: Encoder | None = None) -> CaptionModel:
    """``model.decoder`` (name + params) on top of ``encoder`` (default: ``load_encoder``)."""
    model_cfg = dict(model_cfg)
    if encoder is None:
        encoder, _, _ = load_encoder(model_cfg.get("encoder", {}))
    # One dummy pass tells the decoder the memory size (positions, channels).
    was_training = encoder.training
    encoder.eval()
    with torch.no_grad():
        latent = encoder.forward_features(torch.zeros(1, 3, img_size, img_size))
    encoder.train(was_training)
    _, channels, h, w = latent.shape

    decoder_cfg = dict(model_cfg.get("decoder") or {})
    name = decoder_cfg.pop("name", "lstm_decoder")
    params = dict(decoder_cfg.pop("params", None) or decoder_cfg)
    decoder = MODELS.build(name, vocab_size=vocab_size, memory_dim=channels, num_positions=h * w,
                           **params)
    return CaptionModel(encoder, decoder)


def caption_loss(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Mean cross-entropy over real words (``<pad>`` positions are ignored)."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                           ignore_index=PAD_ID, label_smoothing=label_smoothing)
