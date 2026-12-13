"""The scoring pipeline: features, calibrated model and decision rule, and how it is stored."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tweetclf.features import TextFeatures
from tweetclf.io import SCHEMA_VERSION
from tweetclf.models import CalibratedModel, DecisionRule


@dataclass(frozen=True)
class TextPipeline:
    """Prepared text in, probability of a disaster out."""

    features: TextFeatures
    model: CalibratedModel
    rule: DecisionRule

    def probabilities(self, model_texts: Sequence[str]) -> np.ndarray:
        """Probabilities for texts that were already prepared with ``tweetclf.preprocessing.prepare_text``."""
        return self.model.positive_probability(self.features.transform(model_texts))

    def to_payload(self, model_sha256: str) -> dict[str, Any]:
        """Plain dictionary of fitted scikit-learn objects and numbers: this is what the model file holds."""
        return {
            "schema_version": SCHEMA_VERSION,
            "model_sha256": model_sha256,
            "input_contract": "tweetclf.preprocessing.prepare_text",
            "components": {
                "word_vectorizer": self.features.word_vectorizer,
                "char_vectorizer": self.features.char_vectorizer,
                "selector": self.features.selector,
                "calibrated_classifier": self.model.estimator,
            },
            "decision": {"threshold": self.rule.threshold, "band_low": self.rule.band_low, "band_high": self.rule.band_high},
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> TextPipeline:
        """Rebuild the pipeline from the contents of a model file."""
        parts, decision = payload["components"], payload["decision"]
        return cls(
            features=TextFeatures(parts["word_vectorizer"], parts["char_vectorizer"], parts["selector"]),
            model=CalibratedModel(parts["calibrated_classifier"]),
            rule=DecisionRule(float(decision["threshold"]), float(decision["band_low"]), float(decision["band_high"])),
        )
