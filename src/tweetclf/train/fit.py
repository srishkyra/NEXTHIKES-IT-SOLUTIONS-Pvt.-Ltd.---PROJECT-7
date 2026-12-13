"""Fit the final pipeline: the same steps, settings and calibration folds as the locked notebook model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from tweetclf.features import TextFeatures
from tweetclf.models import CalibratedModel, DecisionRule
from tweetclf.pipeline import TextPipeline
from tweetclf.preprocessing import prepare_text


@dataclass(frozen=True)
class TrainConfig:
    """Settings of the locked model (Sections 8 to 10 of the notebook)."""

    word_params: dict[str, Any] = field(default_factory=lambda: dict(analyzer="word", ngram_range=(1, 1), min_df=5, max_df=0.5, sublinear_tf=False, token_pattern=r"(?u)\b\w+\b"))
    char_params: dict[str, Any] = field(default_factory=lambda: dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_df=1.0, sublinear_tf=True))
    select_k: int = 10_000
    C: float = 1.0
    max_iter: int = 2000
    calibration: str = "sigmoid"
    inner_folds: int = 3
    seed: int = 42
    threshold: float = 0.42
    band_low: float = 0.10666666666666667
    band_high: float = 0.7366666666666667


DEFAULT_CONFIG = TrainConfig()


def fit_pipeline(tweets: Sequence[str], labels: Sequence[int], groups: Sequence[Any], config: TrainConfig = DEFAULT_CONFIG, *, prepared: bool = False) -> TextPipeline:
    """Fit on tweets (prepared with the shared ``prepare_text`` unless ``prepared`` says they already are).

    ``groups`` keeps near-duplicate tweets in the same calibration fold, exactly as in the notebook.
    """
    texts = list(tweets) if prepared else [prepare_text(t) for t in tweets]
    y = np.asarray(labels)
    word = TfidfVectorizer(lowercase=True, norm="l2", use_idf=True, binary=False, **config.word_params).fit(texts)
    char = TfidfVectorizer(lowercase=True, norm="l2", use_idf=True, binary=False, **config.char_params).fit(texts)
    stacked = sparse.hstack([word.transform(texts), char.transform(texts)]).tocsr()
    selector = SelectKBest(chi2, k=min(config.select_k, stacked.shape[1])).fit(stacked, y)
    features = TextFeatures(word, char, selector)
    inner = list(StratifiedGroupKFold(config.inner_folds, shuffle=True, random_state=config.seed).split(np.zeros(len(y)), y, np.asarray(groups)))
    estimator = CalibratedClassifierCV(LogisticRegression(max_iter=config.max_iter, C=config.C), method=config.calibration, cv=inner).fit(features.transform(texts), y)
    return TextPipeline(features, CalibratedModel(estimator), DecisionRule(config.threshold, config.band_low, config.band_high))
