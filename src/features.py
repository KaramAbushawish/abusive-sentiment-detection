"""Cleaning step and TF-IDF features for the classical baselines.

Kept in its own module (not in baselines.py) so saved pipelines can be loaded
from anywhere, e.g. by the Streamlit demo.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.data import full_clean, light_clean


def clean(text: str, lang: str, level: str) -> str:
    if level == "raw":
        return text
    if level == "light":
        return light_clean(text)
    return full_clean(text, lang)


class TextCleaner(BaseEstimator, TransformerMixin):
    """Pipeline step so the saved model cleans raw input exactly like training."""

    def __init__(self, lang: str = "en", level: str = "full"):
        self.lang = lang
        self.level = level

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean(t, self.lang, self.level) for t in X]


def make_features() -> FeatureUnion:
    # lowercase=False: lowercasing is part of the cleaning (Turkish-aware), so "raw" stays raw.
    common = dict(lowercase=False, sublinear_tf=True, min_df=2, max_features=200_000)
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[^\w\s]", **common)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), **common)),
    ])
