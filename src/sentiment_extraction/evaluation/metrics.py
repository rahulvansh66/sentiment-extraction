"""Evaluation metrics."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

SENTIMENT_ABBR = {"positive": "pos", "negative": "neg", "neutral": "neu"}


def jaccard(a, b):
    """Word-level Jaccard, the competition metric."""
    a, b = set(str(a).lower().split()), set(str(b).lower().split())
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def span_metrics(preds: Iterable[str], golds: Iterable[str], sentiments: Iterable[str], prefix: str) -> tuple[dict, np.ndarray]:
    """Span-extraction metrics for one split. Returns ({metric: value}, per-row jaccard).

    {prefix}_jaccard          mean word-level Jaccard (the competition metric)
    {prefix}_jaccard_{pos,neg,neu}   per sentiment
    {prefix}_jaccard_posneg   positive + negative rows only: the part the model actually decides
                              (neutral is answered by the full-tweet rule, so it dilutes the signal)
    {prefix}_exact            share of predictions that equal the gold span exactly (after strip)
    """
    preds, golds, sentiments = list(preds), list(golds), np.asarray(list(sentiments))
    scores = np.array([jaccard(p, g) for p, g in zip(preds, golds)])
    exact = np.array([str(p).strip() == str(g).strip() for p, g in zip(preds, golds)])
    out = {f"{prefix}_jaccard": float(scores.mean()), f"{prefix}_exact": float(exact.mean())}
    for sent, mean in pd.Series(scores).groupby(sentiments).mean().items():
        out[f"{prefix}_jaccard_{SENTIMENT_ABBR.get(sent, sent[:3])}"] = float(mean)
    posneg = sentiments != "neutral"
    if posneg.any():
        out[f"{prefix}_jaccard_posneg"] = float(scores[posneg].mean())
    return out, scores
