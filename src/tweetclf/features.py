"""The fitted feature extractor: word and character TF-IDF followed by the chi-squared column selection.

The class only transforms. The vectorisers and the selector are fitted in ``tweetclf.train`` and arrive here as
fitted scikit-learn objects, so the scoring side never needs the training code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest


class TextFeatures:
    """Word TF-IDF and character (within word boundaries) TF-IDF joined side by side, then column-selected."""

    def __init__(self, word_vectorizer: TfidfVectorizer, char_vectorizer: TfidfVectorizer, selector: SelectKBest) -> None:
        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer
        self.selector = selector

    @property
    def n_features(self) -> int:
        """Number of columns after the selection."""
        return int(self.selector.get_support().sum())

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Feature matrix (rows follow the order of ``texts``); an empty or unknown-word text gives a zero row."""
        stacked = sparse.hstack([self.word_vectorizer.transform(texts), self.char_vectorizer.transform(texts)]).tocsr()
        return sparse.csr_matrix(self.selector.transform(stacked))

    def feature_names(self) -> np.ndarray:
        """Names of the selected columns: ``w:`` for words and ``c:`` for character n-grams."""
        names = np.concatenate(
            [
                np.array(["w:" + t for t in self.word_vectorizer.get_feature_names_out()]),
                np.array(["c:" + t for t in self.char_vectorizer.get_feature_names_out()]),
            ]
        )
        return names[self.selector.get_support()]
