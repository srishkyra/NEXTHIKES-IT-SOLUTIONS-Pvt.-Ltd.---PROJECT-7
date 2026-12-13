"""The calibrated classifier and the decision rule (threshold and uncertain band)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

LABEL_NAMES = {0: "not a disaster", 1: "disaster"}


@dataclass(frozen=True)
class DecisionRule:
    """Turns a probability into a label and a confidence band.

    A tweet is labelled a disaster when the probability reaches ``threshold``. Probabilities from ``band_low`` to
    ``band_high`` (both included) are "uncertain": the model labels automatically only outside that band.
    """

    threshold: float
    band_low: float
    band_high: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.band_low <= self.band_high <= 1.0 and 0.0 <= self.threshold <= 1.0):
            raise ValueError("threshold and band edges must lie in [0, 1] with band_low <= band_high")

    def label(self, probability: float) -> int:
        """1 for a disaster, 0 otherwise."""
        return int(probability >= self.threshold)

    def band(self, probability: float) -> str:
        """ "confident" outside the uncertain band, "uncertain" inside it."""
        return "confident" if (probability < self.band_low or probability > self.band_high) else "uncertain"


class CalibratedModel:
    """A fitted, calibrated scikit-learn classifier that reports the probability of the positive class."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def positive_probability(self, features: Any) -> np.ndarray:
        """Probability of a disaster for each row of ``features``."""
        return np.asarray(self.estimator.predict_proba(features))[:, 1]
