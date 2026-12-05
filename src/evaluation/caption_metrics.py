"""Caption metrics: BLEU-1..4, ROUGE-L and CIDEr-D, each against 10 references per image.

    scores = caption_metrics(hypotheses, references)   # list[str], list[list[str]]
    # {"bleu1": .., "bleu2": .., "bleu3": .., "bleu4": .., "rouge_l": .., "cider": ..}

Inputs are cleaned, space-separated captions (run ``clean_caption`` on both sides first).

* **BLEU-n** (Papineni et al., 2002): geometric mean of clipped 1..n-gram *precision* over the
  whole corpus, times a brevity penalty for captions shorter than the references. Rewards
  using the same words and short phrases as the humans. Corpus level, as in COCO.
* **ROUGE-L** (Lin, 2004): longest common subsequence between the caption and a reference,
  turned into recall and precision (best reference each) and an F-score with beta = 1.2.
  Rewards getting words in the right order even with gaps. Mean over images.
* **CIDEr-D** (Vedantam et al., 2015): cosine similarity of TF-IDF weighted 1..4-gram vectors,
  averaged over references, with clipping and a length penalty (sigma = 6), times 10.
  N-grams that every caption uses ("this bird has") get a low weight, so it rewards the
  *specific* details that set an image apart. The IDF comes from the references of the
  evaluated split, so scores of different splits are not directly comparable.

ROUGE-L and CIDEr-D follow the formulas of the COCO caption evaluation code
(``pycocoevalcap``, ``rouge.py`` and ``cider_scorer.py``) so the scores can be compared with
published results; the tests check them on small hand-computed examples.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter, defaultdict

from nltk.translate.bleu_score import corpus_bleu

BLEU_WEIGHTS = {
    "bleu1": (1.0,),
    "bleu2": (0.5, 0.5),
    "bleu3": (1 / 3, 1 / 3, 1 / 3),
    "bleu4": (0.25, 0.25, 0.25, 0.25),
}


def _check(hypotheses: list[str], references: list[list[str]]) -> None:
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} reference lists")
    if not hypotheses:
        raise ValueError("No captions to score")
    if any(not refs for refs in references):
        raise ValueError("Every image needs at least one reference caption")


# ------------------------------------------------------------------------------- BLEU

def bleu_scores(hypotheses: list[str], references: list[list[str]]) -> dict[str, float]:
    """Corpus BLEU-1..4 (no smoothing; an empty caption simply matches nothing)."""
    _check(hypotheses, references)
    hyp_tokens = [h.split() for h in hypotheses]
    ref_tokens = [[r.split() for r in refs] for refs in references]
    with warnings.catch_warnings():     # nltk warns whenever an n-gram order has no match
        warnings.simplefilter("ignore", UserWarning)
        return {name: float(corpus_bleu(ref_tokens, hyp_tokens, weights=w))
                for name, w in BLEU_WEIGHTS.items()}


# ---------------------------------------------------------------------------- ROUGE-L

def _lcs(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence (dynamic programming, O(len a * len b))."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_per_image(hypothesis: str, references: list[str], beta: float = 1.2) -> float:
    hyp = hypothesis.split()
    if not hyp:
        return 0.0
    precisions, recalls = [], []
    for ref in references:
        ref_tokens = ref.split()
        lcs = _lcs(hyp, ref_tokens)
        precisions.append(lcs / len(hyp))
        recalls.append(lcs / len(ref_tokens) if ref_tokens else 0.0)
    p, r = max(precisions), max(recalls)
    if p == 0 or r == 0:
        return 0.0
    return ((1 + beta ** 2) * p * r) / (r + beta ** 2 * p)


def rouge_l(hypotheses: list[str], references: list[list[str]]) -> tuple[float, list[float]]:
    """Mean ROUGE-L and the per-image scores (used to pick good and bad examples)."""
    _check(hypotheses, references)
    per_image = [rouge_l_per_image(h, refs) for h, refs in zip(hypotheses, references)]
    return sum(per_image) / len(per_image), per_image


# ---------------------------------------------------------------------------- CIDEr-D

def _ngrams(words: list[str], n_max: int = 4) -> Counter:
    return Counter(tuple(words[i:i + n]) for n in range(1, n_max + 1)
                   for i in range(len(words) - n + 1))


def cider_d(hypotheses: list[str], references: list[list[str]], n_max: int = 4,
            sigma: float = 6.0) -> tuple[float, list[float]]:
    """Mean CIDEr-D and the per-image scores."""
    _check(hypotheses, references)
    ref_counts = [[_ngrams(r.split(), n_max) for r in refs] for refs in references]
    hyp_counts = [_ngrams(h.split(), n_max) for h in hypotheses]

    # Document frequency: in how many images' reference sets an n-gram appears.
    df: Counter = Counter()
    for refs in ref_counts:
        df.update(set(g for counts in refs for g in counts))
    log_n_images = math.log(float(len(references)))

    def vectorize(counts: Counter):
        vec = [defaultdict(float) for _ in range(n_max)]
        norm = [0.0] * n_max
        length = 0
        for gram, tf in counts.items():
            n = len(gram) - 1
            vec[n][gram] = float(tf) * (log_n_images - math.log(max(1.0, df[gram])))
            norm[n] += vec[n][gram] ** 2
            if n == 1:          # same as pycocoevalcap: the "length" counts bigrams
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def similarity(hyp, ref) -> list[float]:
        (vh, nh, lh), (vr, nr, lr) = hyp, ref
        delta = float(lh - lr)
        val = [0.0] * n_max
        for n in range(n_max):
            for gram, weight in vh[n].items():
                val[n] += min(weight, vr[n][gram]) * vr[n][gram]   # clipped (the "-D")
            if nh[n] != 0 and nr[n] != 0:
                val[n] /= nh[n] * nr[n]
            val[n] *= math.exp(-(delta ** 2) / (2 * sigma ** 2))
        return val

    per_image = []
    for hyp, refs in zip(hyp_counts, ref_counts):
        h = vectorize(hyp)
        total = [0.0] * n_max
        for ref in refs:
            total = [a + b for a, b in zip(total, similarity(h, vectorize(ref)))]
        per_image.append(sum(total) / n_max / len(refs) * 10.0)
    return sum(per_image) / len(per_image), per_image


# ------------------------------------------------------------------------------ all at once

def caption_metrics(hypotheses: list[str], references: list[list[str]]) -> dict[str, float]:
    """BLEU-1..4, ROUGE-L and CIDEr-D, plus the mean caption length and vocabulary used."""
    scores = bleu_scores(hypotheses, references)
    scores["rouge_l"], _ = rouge_l(hypotheses, references)
    scores["cider"], _ = cider_d(hypotheses, references)
    words = [h.split() for h in hypotheses]
    scores["mean_length"] = sum(map(len, words)) / len(words)
    scores["distinct_words"] = len({w for ws in words for w in ws})
    return scores
