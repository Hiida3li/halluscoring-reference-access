"""Metrics on the three scoring splits, and paired bootstrap intervals.

Splits: full dev (1,300 rows), clean dev (the 800 dev rows whose question is not
in the official training file) and held-out (task1.2 dev, 200 rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from halluscoring.data import TaskData

SPLITS = ("full_dev", "clean_dev", "heldout")
KEY = ["split", "id", "generator"]


def label_table(data: TaskData) -> pd.DataFrame:
    """split, id, generator, label and clean flag, in the order of the kit files."""
    dev = data.dev[["id", "generator", "label"]].assign(split="dev", clean=data.clean_mask)
    heldout = data.heldout[["id", "generator", "label"]].assign(split="heldout", clean=False)
    return pd.concat([dev, heldout], ignore_index=True)[[*KEY, "label", "clean"]]


def split_rows(labels: pd.DataFrame) -> dict[str, np.ndarray]:
    is_dev = (labels["split"] == "dev").to_numpy()
    return {
        "full_dev": np.flatnonzero(is_dev),
        "clean_dev": np.flatnonzero(is_dev & labels["clean"].to_numpy()),
        "heldout": np.flatnonzero((labels["split"] == "heldout").to_numpy()),
    }


def align(scores: pd.DataFrame, labels: pd.DataFrame, name: str) -> pd.DataFrame:
    """Check that a scores file has exactly the scoring rows, in the same order."""
    if len(scores) != len(labels) or not scores[KEY].astype(str).equals(labels[KEY].astype(str)):
        raise ValueError(f"{name}: rows do not match the scoring splits")
    return scores


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "f1_macro": float(f1_score(y, (p >= threshold).astype(int), average="macro")),
        "auc_pr": float(average_precision_score(y, p)),
    }


def resample_rows(n: int, resamples: int, seed: int) -> np.ndarray:
    """Row indices of every bootstrap resample, the same for every model."""
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def bootstrap_auc(y: np.ndarray, p: np.ndarray, rows: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """ROC-AUC of every resample, from average ranks (same value as roc_auc_score)."""
    out = np.empty(len(rows))
    for start in range(0, len(rows), chunk):
        idx = rows[start : start + chunk]
        yy, ranks = y[idx], rankdata(p[idx], axis=1)
        pos = yy.sum(axis=1)
        neg = yy.shape[1] - pos
        out[start : start + chunk] = ((ranks * yy).sum(axis=1) - pos * (pos + 1) / 2) / (pos * neg)
    return out


def paired_difference(
    y: np.ndarray, runs_a: list[np.ndarray], runs_b: list[np.ndarray], rows: np.ndarray
) -> tuple[float, float, float]:
    """Mean AUC of B minus mean AUC of A (means over seeds), with a 95% interval.

    Every model and seed is scored on the same resampled rows, so the
    interval is paired.
    """
    point = np.mean([roc_auc_score(y, p) for p in runs_b]) - np.mean(
        [roc_auc_score(y, p) for p in runs_a]
    )
    boot = np.mean([bootstrap_auc(y, p, rows) for p in runs_b], axis=0) - np.mean(
        [bootstrap_auc(y, p, rows) for p in runs_a], axis=0
    )
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(point), float(low), float(high)
