"""Scoring side of the package. It imports the shared modules and never anything from ``tweetclf.train``."""

from tweetclf.inference.explain import Explanation, LinearExplainer, WordContribution
from tweetclf.inference.predict import Prediction, Predictor
from tweetclf.inference.validation import CheckedText, InputError, check_keyword, check_text

__all__ = ["CheckedText", "Explanation", "InputError", "LinearExplainer", "Prediction", "Predictor", "WordContribution", "check_keyword", "check_text"]
