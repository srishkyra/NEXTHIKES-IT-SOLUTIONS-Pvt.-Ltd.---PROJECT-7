"""Numerical building blocks for drift monitoring (the full specification and report come in 12.8)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from tweetclf import preprocessing as prep

PROFILE_FIELDS = ("n_chars", "n_words", "has_url", "has_hashtag", "has_mention")


def text_profile(texts: Sequence[str]) -> dict[str, np.ndarray]:
    """Per-text length, word count and link, hashtag and mention indicators (1.0 or 0.0)."""
    return {
        "n_chars": np.array([len(t) for t in texts], dtype=float),
        "n_words": np.array([prep.count_words(t) for t in texts], dtype=float),
        "has_url": np.array([float(prep.count_urls(t) > 0) for t in texts]),
        "has_hashtag": np.array([float(prep.count_hashtags(t) > 0) for t in texts]),
        "has_mention": np.array([float(prep.count_mentions(t) > 0) for t in texts]),
    }


def psi_from_counts(reference_counts: Sequence[float], current_counts: Sequence[float], epsilon: float = 1e-4) -> float:
    """Population stability index of two histograms with the same bins (empty bins are floored at ``epsilon``)."""
    ref = np.asarray(reference_counts, dtype=float)
    cur = np.asarray(current_counts, dtype=float)
    if ref.shape != cur.shape or ref.sum() <= 0 or cur.sum() <= 0:
        raise ValueError("histograms must have the same bins and at least one observation each")
    expected = np.clip(ref / ref.sum(), epsilon, None)
    actual = np.clip(cur / cur.sum(), epsilon, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10, epsilon: float = 1e-4) -> float:
    """Population stability index of a numeric variable; the bins are quantiles of the reference sample."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    interior = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
    edges = np.concatenate([[-np.inf], interior, [np.inf]])
    return psi_from_counts(np.histogram(ref, edges)[0], np.histogram(cur, edges)[0], epsilon)


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float:
    """Kolmogorov-Smirnov distance between two samples (an effect size, not a p-value)."""
    return float(stats.ks_2samp(reference, current).statistic)
