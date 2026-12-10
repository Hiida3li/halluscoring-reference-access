"""Two cheap CPU baselines that show how much the encoders add.

- Reference-aware: 1 - cosine similarity of character n-grams of the gold and
  generated answers. Needs no labels.
- Reference-free: TF-IDF logistic regression on the question and the answer.

Both use the same training rows as the encoders (training minus validation).
Their settings are fixed in advance and are not tuned on any split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASELINES = {
    "baseline-chargram-sim": "nli",
    "baseline-tfidf-lr": "qa",
}


def _char_vectorizer(min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=min_df)


def chargram_scores(train: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
    """Hallucination score = 1 - similarity of the gold and generated answers."""
    vec = _char_vectorizer(min_df=1).fit(pd.concat([train["gold_answer"], train["answer"]]))
    gold, answer = vec.transform(scored["gold_answer"]), vec.transform(scored["answer"])
    similarity = np.asarray(gold.multiply(answer).sum(axis=1)).ravel()  # rows have unit length
    return np.clip(1.0 - similarity, 0.0, 1.0)


def tfidf_lr_scores(train: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
    """p(hallucinated) from logistic regression on character n-grams of question + answer."""

    def text(df: pd.DataFrame) -> pd.Series:
        return df["question"] + " | " + df["answer"]

    vec = _char_vectorizer(min_df=2)
    model = LogisticRegression(alpha=1.0, max_iter=2000)  # alpha = 1 / C, so C = 1
    model.fit(vec.fit_transform(text(train)), train["label"])
    return model.predict_proba(vec.transform(text(scored)))[:, 1]


def baseline_scores(name: str, train: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
    if name == "baseline-chargram-sim":
        return chargram_scores(train, scored)
    if name == "baseline-tfidf-lr":
        return tfidf_lr_scores(train, scored)
    raise ValueError(name)
