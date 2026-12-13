"""Word-level explanations that are consistent with the served model (12.4).

The served probability is the mean of three sigmoid-calibrated logistic regressions (one per calibration fold). Each
fold's log-odds is LINEAR in the feature vector: ``logit_i = -(a_i * (w_i . x + c_i) + b_i)``. So every selected
feature has an exact contribution ``-a_i * w_ij * x_j`` to every fold's log-odds. The explanation reports the mean of
the three folds, split over the words of the tweet:

* a word feature (``w:``) belongs to the word that produced it;
* a character n-gram (``c:``) belongs to the word it was cut from (``char_wb`` never crosses a space);
* a feature that occurs several times is shared equally between its occurrences.

Everything adds up: the contributions of all words plus the base value equal the mean log-odds of the three folds,
and the three fold log-odds reproduce the served probability. Tests check both identities.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from tweetclf.features import TextFeatures


@dataclass(frozen=True)
class WordContribution:
    """One whitespace-separated piece of the prepared text and its share of the log-odds."""

    text: str
    contribution: float


@dataclass(frozen=True)
class Explanation:
    """Why the model scored a text the way it did. Positive contributions push towards "disaster"."""

    text_as_read: str
    words: tuple[WordContribution, ...]
    base: float  # mean log-odds of a text with no known features
    score: float  # mean log-odds of the three calibrated fits (= base + sum of contributions)
    fold_logits: tuple[float, ...]  # the log-odds of each fit
    probability: float  # mean of the three calibrated probabilities (the served probability)

    def to_dict(self, top: int = 5) -> dict[str, Any]:
        """JSON-ready dictionary with the largest contributions in each direction."""
        ranked = sorted((w for w in self.words if w.contribution != 0.0), key=lambda w: w.contribution)
        toward_not = [w for w in ranked if w.contribution < 0][:top]
        toward_disaster = [w for w in reversed(ranked) if w.contribution > 0][:top]
        return {
            "unit": "log-odds",
            "text_as_read": self.text_as_read,
            "base": self.base,
            "score": self.score,
            "fold_logits": list(self.fold_logits),
            "probability": self.probability,
            "words": [{"text": w.text, "contribution": w.contribution} for w in self.words],
            "top_disaster": [{"text": w.text, "contribution": w.contribution} for w in toward_disaster],
            "top_not_disaster": [{"text": w.text, "contribution": w.contribution} for w in toward_not],
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class LinearExplainer:
    """Exact per-word contributions for a model made of calibrated logistic regressions on ``TextFeatures``."""

    def __init__(self, features: TextFeatures, calibrated_estimator: Any) -> None:
        fits = list(calibrated_estimator.calibrated_classifiers_)
        weights, intercepts = [], []
        for fit in fits:
            if len(fit.calibrators) != 1 or fit.method != "sigmoid":
                raise ValueError("the explainer needs a binary, sigmoid-calibrated model")
            calibrator = fit.calibrators[0]
            a, b = float(calibrator.a_), float(calibrator.b_)
            lr = fit.estimator
            weights.append(-a * np.asarray(lr.coef_, dtype=float).ravel())
            intercepts.append(-(a * float(np.asarray(lr.intercept_).ravel()[0]) + b))
        self.features = features
        self.weights = np.vstack(weights)  # one row per fit: the log-odds weight of every selected feature
        self.intercepts = np.asarray(intercepts)
        self.mean_weights = self.weights.mean(axis=0)
        names = features.feature_names()
        self._index = {name: i for i, name in enumerate(names)}
        self._word_analyzer = features.word_vectorizer.build_analyzer()
        self._char_analyzer = features.char_vectorizer.build_analyzer()

    def _chunk_features(self, chunk: str) -> Counter[int]:
        """Selected feature columns produced by one whitespace-separated chunk, with their counts."""
        found: Counter[int] = Counter()
        for token in self._word_analyzer(chunk):
            j = self._index.get("w:" + token)
            if j is not None:
                found[j] += 1
        for gram in self._char_analyzer(chunk):
            j = self._index.get("c:" + gram)
            if j is not None:
                found[j] += 1
        return found

    def explain(self, model_text: str) -> Explanation:
        """Explain one prepared text (the string the model reads)."""
        x = np.asarray(self.features.transform([model_text]).todense()).ravel()
        fold_logits = self.weights @ x + self.intercepts
        chunks = model_text.split()
        per_chunk = [self._chunk_features(c) for c in chunks]
        totals: Counter[int] = Counter()
        for found in per_chunk:
            totals.update(found)
        words = []
        for chunk, found in zip(chunks, per_chunk):
            share = sum(self.mean_weights[j] * x[j] * n / totals[j] for j, n in found.items())
            words.append(WordContribution(chunk, float(share)))
        return Explanation(
            text_as_read=model_text,
            words=tuple(words),
            base=float(self.intercepts.mean()),
            score=float(fold_logits.mean()),
            fold_logits=tuple(float(v) for v in fold_logits),
            probability=float(_sigmoid(fold_logits).mean()),
        )
