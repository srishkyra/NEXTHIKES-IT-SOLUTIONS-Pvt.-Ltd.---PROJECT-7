"""The Predictor: prepared text, features, calibrated model, threshold and band, with the model's identity."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tweetclf.inference.explain import Explanation, LinearExplainer
from tweetclf.inference.validation import MAX_TEXT_CHARS, InputError, check_keyword, check_text
from tweetclf.io import LoadedModel, load_model
from tweetclf.models import LABEL_NAMES
from tweetclf.pipeline import TextPipeline

CHUNK_SIZE = 1000


@dataclass(frozen=True)
class Prediction:
    """The answer for one text. A rejected text has ``status == "rejected"`` and an ``error``."""

    status: str
    label: int | None
    label_name: str | None
    probability: float | None
    threshold: float
    band: str | None
    decision: str
    review_reasons: tuple[str, ...]
    warnings: tuple[dict[str, str], ...]
    error: dict[str, object] | None
    model_version: str
    model_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary (the probability keeps full precision)."""
        return {
            "status": self.status,
            "label": self.label,
            "label_name": self.label_name,
            "probability": self.probability,
            "threshold": self.threshold,
            "band": self.band,
            "decision": self.decision,
            "review_reasons": list(self.review_reasons),
            "warnings": list(self.warnings),
            "error": self.error,
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
        }


class Predictor:
    """Scores tweets with a verified model. Build one with ``Predictor.load``; it is safe to share between threads."""

    def __init__(self, pipeline: TextPipeline, metadata: dict[str, Any], load_warnings: Sequence[str] = (), max_chars: int = MAX_TEXT_CHARS) -> None:
        self.pipeline = pipeline
        self.metadata = metadata
        self.load_warnings = tuple(load_warnings)
        self.max_chars = max_chars
        self._explainer: LinearExplainer | None = None

    @classmethod
    def load(cls, model_dir: str | Path, *, expected_sha256: str | None = None, strict_versions: bool = False, max_chars: int = MAX_TEXT_CHARS) -> Predictor:
        """Load the model in ``model_dir``; raises when its hash, schema or (in strict mode) library versions differ."""
        loaded: LoadedModel = load_model(model_dir, expected_sha256=expected_sha256, strict_versions=strict_versions)
        return cls(TextPipeline.from_payload(loaded.payload), loaded.metadata, loaded.warnings, max_chars)

    @property
    def model_version(self) -> str:
        """Version string of the model, for example ``nb2-LR-L2-sigmoid-e9e1b5dd2a4f``."""
        return str(self.metadata["model_version"])

    @property
    def model_sha256(self) -> str:
        """Hash that identifies the locked model (the hash recorded in results.json)."""
        return str(self.metadata["model_sha256"])

    @property
    def artifact_sha256(self) -> str:
        """Hash of the serving file that was loaded."""
        return str(self.metadata["artifact_sha256"])

    @property
    def threshold(self) -> float:
        """Decision threshold."""
        return self.pipeline.rule.threshold

    def score_model_input(self, model_texts: Sequence[str]) -> np.ndarray:
        """Probabilities for texts that are already the model input: no validation, no repair, no truncation."""
        out = np.empty(len(model_texts))
        for start in range(0, len(model_texts), CHUNK_SIZE):
            out[start : start + CHUNK_SIZE] = self.pipeline.probabilities(list(model_texts[start : start + CHUNK_SIZE]))
        return out

    def predict(self, texts: str | Sequence[object], keyword: object = None, *, on_invalid: str = "raise") -> list[Prediction]:
        """Predict for one text or a list of texts; always returns a list in the order of the input.

        ``keyword`` is accepted for compatibility and validated, but the final model does not use it. With
        ``on_invalid="raise"`` the first bad text raises ``InputError`` (with its index); with ``"mark"`` it
        becomes a rejected ``Prediction`` and the others are still scored.
        """
        if on_invalid not in ("raise", "mark"):
            raise ValueError("on_invalid must be 'raise' or 'mark'")
        items: list[object] = [texts] if isinstance(texts, str) or texts is None else list(texts)
        keywords: list[object] = list(keyword) if isinstance(keyword, (list, tuple)) else [keyword] * len(items)
        if len(keywords) != len(items):
            raise InputError("keyword_length", "keyword must be one value or one value per text")
        checked, rejected = {}, {}
        for i, (value, kw) in enumerate(zip(items, keywords)):
            try:
                check_keyword(kw)
                checked[i] = check_text(value, max_chars=self.max_chars)
            except InputError as error:
                error.index = i
                if on_invalid == "raise":
                    raise
                rejected[i] = error
        order = sorted(checked)
        probabilities = self.score_model_input([checked[i].model_text for i in order])
        scored = dict(zip(order, probabilities))
        return [self._rejected(rejected[i]) if i in rejected else self._scored(float(scored[i]), checked[i]) for i in range(len(items))]

    def explain(self, text: object, keyword: object = None) -> tuple[Prediction, Explanation]:
        """The prediction for one text together with the contribution of each of its words (raises ``InputError``)."""
        check_keyword(keyword)
        checked = check_text(text, max_chars=self.max_chars)
        prediction = self.predict([text], keyword)[0]
        if self._explainer is None:
            self._explainer = LinearExplainer(self.pipeline.features, self.pipeline.model.estimator)
        return prediction, self._explainer.explain(checked.model_text)

    def predict_one(self, text: object, keyword: object = None) -> Prediction:
        """Convenience wrapper for a single text."""
        return self.predict([text], keyword)[0]

    def _scored(self, probability: float, checked: Any) -> Prediction:
        rule = self.pipeline.rule
        band, label = rule.band(probability), rule.label(probability)
        reasons = (["uncertain_band"] if band == "uncertain" else []) + list(checked.review_reasons)
        return Prediction("ok", label, LABEL_NAMES[label], probability, rule.threshold, band, "needs_human_review" if reasons else "automatic", tuple(reasons), tuple(w.to_dict() for w in checked.warnings), None, self.model_version, self.model_sha256)

    def _rejected(self, error: InputError) -> Prediction:
        return Prediction("rejected", None, None, None, self.threshold, None, "rejected", (), (), error.to_dict(), self.model_version, self.model_sha256)
