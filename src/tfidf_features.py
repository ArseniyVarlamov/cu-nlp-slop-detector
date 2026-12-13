"""
Enhanced dual-view TF-IDF (raw text + Markdown-stripped text, char_wb 2-5 + word 1-2)
linear classifier module (shared between research experiments and final predict.py).
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

MAX_CHARS = 12000
RE_MD_STRIP = re.compile(r"^#{1,6}\s+|\*\*|__|^\s*[-*•]\s+|`{1,3}", re.MULTILINE)


def strip_md(text: str) -> str:
    return RE_MD_STRIP.sub(" ", (text or "")[:MAX_CHARS])


class DualViewTfidfDetector:
    """
    Combines:
      1. Character n-grams (2..5, char_wb) on Markdown-stripped text (resists Markdown confounder!)
      2. Word n-grams (1..2) on Markdown-stripped text
      3. Character n-grams (2..4, char_wb) on raw text (captures punctuation/typography signals)
    Fit with L2 LogisticRegression (class_weight='balanced').
    """
    def __init__(self, C: float = 2.0):
        self.C = C
        self.vec_char_strip = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), max_features=250000, sublinear_tf=True, min_df=3, dtype=np.float32
        )
        self.vec_word_strip = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=150000, sublinear_tf=True, min_df=3,
            token_pattern=r"(?u)\b\w+\b", dtype=np.float32
        )
        self.vec_char_raw = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=150000, sublinear_tf=True, min_df=3, dtype=np.float32
        )
        self.clf = LogisticRegression(C=self.C, max_iter=1500, class_weight="balanced", solver="lbfgs")

    def _transform(self, texts: Sequence[str], fit: bool = False):
        raw = [(t or "")[:MAX_CHARS] for t in texts]
        stripped = [strip_md(t) for t in raw]
        if fit:
            X1 = self.vec_char_strip.fit_transform(stripped)
            X2 = self.vec_word_strip.fit_transform(stripped)
            X3 = self.vec_char_raw.fit_transform(raw)
        else:
            X1 = self.vec_char_strip.transform(stripped)
            X2 = self.vec_word_strip.transform(stripped)
            X3 = self.vec_char_raw.transform(raw)
        return hstack([X1, X2, X3]).tocsr()

    def fit(self, texts: Sequence[str], y: np.ndarray) -> "DualViewTfidfDetector":
        X = self._transform(texts, fit=True)
        self.clf.fit(X, y)
        return self

    def decision_function(self, texts: Sequence[str]) -> np.ndarray:
        X = self._transform(texts, fit=False)
        return self.clf.decision_function(X).astype(np.float32)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        X = self._transform(texts, fit=False)
        return self.clf.predict_proba(X)[:, 1].astype(np.float32)


class StrippedSvcDetector:
    """
    Markdown-stripped high-order subword + phrase SVM (char_wb 3..6 + word 1..3).
    Orthogonal L2-margin boundary improves unseen-family LOFO generalization (+1.6% mean TPR@1%FPR).
    """
    def __init__(self, C: float = 0.4):
        self.C = C
        self.vec_char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 6), max_features=120000, sublinear_tf=True, min_df=4, dtype=np.float32
        )
        self.vec_word = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 3), max_features=80000, sublinear_tf=True, min_df=3, dtype=np.float32
        )
        self.clf = LinearSVC(C=self.C, class_weight="balanced", random_state=42)

    def _transform(self, texts: Sequence[str], fit: bool = False):
        stripped = [strip_md(t) for t in texts]
        if fit:
            X1 = self.vec_char.fit_transform(stripped)
            X2 = self.vec_word.fit_transform(stripped)
        else:
            X1 = self.vec_char.transform(stripped)
            X2 = self.vec_word.transform(stripped)
        return hstack([X1, X2]).tocsr()

    def fit(self, texts: Sequence[str], y: np.ndarray) -> "StrippedSvcDetector":
        X = self._transform(texts, fit=True)
        self.clf.fit(X, y)
        return self

    def decision_function(self, texts: Sequence[str]) -> np.ndarray:
        X = self._transform(texts, fit=False)
        return self.clf.decision_function(X).astype(np.float32)
