"""Load the task data and build the sets used for training and scoring.

A row is named by its starter-kit ID and its generator. Committed files hold
these names and scores only, never question or answer text.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from halluscoring.settings import Settings, SetupError

KIT_COLUMNS = {
    "ID": "id",
    "Question": "question",
    "Gold Answer": "gold_answer",
    "Generator_model": "generator",
    "Generated_answer": "answer",
    "Label": "label",
}
TEXT_COLUMNS = ("question", "gold_answer", "answer")
# Generator name given to rows that exist only in the team's review file.
REVIEW_EXTRA = "review_extra"
# Which text goes first in the encoder input; the generated answer always goes second.
FIRST_TEXT = {"qa": "question", "nli": "gold_answer", "kd": "question"}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Strip text, as the original notebook did, and fix the column types."""
    df = df.copy()
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def read_kit_file(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = set(KIT_COLUMNS) - set(df.columns)
    if missing:
        raise SetupError(f"{path}: missing columns {sorted(missing)}")
    return _tidy(df.rename(columns=KIT_COLUMNS)[list(KIT_COLUMNS.values())])


def read_team_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    df = df.rename(columns={"model_answer": "answer"})
    needed = ["id", "question", "gold_answer", "answer", "label"]
    if set(needed) - set(df.columns):
        raise SetupError(f"{path}: expected columns {needed}")
    return _tidy(df[needed])


def kit_path(settings: Settings, name: str) -> Path:
    return settings.paths.data_root / "kit" / name


def fetch_kit(settings: Settings, log=print) -> None:
    """Download the pinned kit files from GitHub and check their SHA-256."""
    kit = settings.kit
    for name, expected in kit.sha256.items():
        target = kit_path(settings, name)
        if target.exists() and sha256_of(target) == expected:
            log(f"ok        {name}")
            continue
        url = f"https://raw.githubusercontent.com/{kit.repo}/{kit.commit}/{name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response:
            tmp.write_bytes(response.read())
        got = sha256_of(tmp)
        if got != expected:
            tmp.unlink()
            raise SetupError(f"{url}: SHA-256 is {got}, expected {expected}")
        tmp.replace(target)
        log(f"download  {name}")


def _checked(settings: Settings, name: str) -> Path:
    path = kit_path(settings, name)
    if not path.exists():
        raise SetupError(f"{path} not found: run `python -m halluscoring fetch-data` first")
    if sha256_of(path) != settings.kit.sha256[name]:
        raise SetupError(f"{path}: SHA-256 differs from configs/experiments.toml")
    return path


def team_labels_path(settings: Settings) -> Path:
    path = settings.paths.data_root / settings.team_labels.file
    if not path.exists():
        raise SetupError(f"{path} not found: put the team's merged_reviews.csv there")
    if sha256_of(path) != settings.team_labels.sha256:
        raise SetupError(f"{path}: SHA-256 differs from configs/experiments.toml")
    return path


@dataclass(frozen=True)
class CorrectionSummary:
    official_rows: int
    review_rows: int
    matched_rows: int
    relabelled: int
    one_to_zero: int
    zero_to_one: int
    extra_rows: int
    total_rows: int


def apply_team_labels(
    official: pd.DataFrame, reviews: pd.DataFrame
) -> tuple[pd.DataFrame, CorrectionSummary]:
    """Rebuild the 4,713-row training set used for the published E01-E06 runs.

    Same rule as the original notebook: a review row replaces the label of every
    official row with the same question and answer text. Review rows that match
    no official row are added at the end as new rows.
    """
    key = ["question", "answer"]
    if reviews.duplicated(key).any():
        raise SetupError("team labels: two review rows share the same question and answer")
    review_label = reviews.set_index(key)["label"]
    matched = review_label.reindex(pd.MultiIndex.from_frame(official[key])).to_numpy()
    found = ~pd.isna(matched)
    new_label = np.where(found, matched, official["label"].to_numpy()).astype(int)
    changed = found & (new_label != official["label"].to_numpy())

    out = official.copy()
    out["label"] = new_label
    out["source"] = "official"
    official_keys = set(zip(official["question"], official["answer"], strict=True))
    pairs = zip(reviews["question"], reviews["answer"], strict=True)
    is_extra = [k not in official_keys for k in pairs]
    extra = reviews[is_extra].assign(generator=REVIEW_EXTRA, source="review_extra")
    out = pd.concat([out, extra[out.columns]], ignore_index=True)

    old = official["label"].to_numpy()
    summary = CorrectionSummary(
        official_rows=len(official),
        review_rows=len(reviews),
        matched_rows=int(found.sum()),
        relabelled=int(changed.sum()),
        one_to_zero=int((changed & (old == 1)).sum()),
        zero_to_one=int((changed & (old == 0)).sum()),
        extra_rows=len(extra),
        total_rows=len(out),
    )
    return out, summary


@dataclass(frozen=True)
class TaskData:
    official_train: pd.DataFrame
    dev: pd.DataFrame
    heldout: pd.DataFrame
    train: pd.DataFrame | None = None  # official rows with the team's labels
    corrections: CorrectionSummary | None = None

    @property
    def clean_mask(self) -> np.ndarray:
        """Dev rows whose question is not in the official training file."""
        return ~self.dev["question"].isin(set(self.official_train["question"])).to_numpy()


def load_task_data(settings: Settings, with_team_labels: bool = True) -> TaskData:
    kit = settings.kit
    official = read_kit_file(_checked(settings, kit.train))
    dev = read_kit_file(_checked(settings, kit.dev))
    heldout = read_kit_file(_checked(settings, kit.heldout))
    if not with_team_labels:
        return TaskData(official, dev, heldout)
    reviews = read_team_labels(team_labels_path(settings))
    train, summary = apply_team_labels(official, reviews)
    return TaskData(official, dev, heldout, train, summary)


def question_groups(df: pd.DataFrame) -> np.ndarray:
    """Group rows that share an ID or a question text, so no question is split.

    Two question texts appear under two IDs each, and the team edited the
    question text of 8 rows, so neither the ID nor the text alone is enough.
    """
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def root(node: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row_id, question in zip(df["id"], df["question"], strict=True):
        a, b = root(("id", row_id)), root(("question", question))
        if a != b:
            parent[b] = a
    numbers: dict[tuple[str, str], int] = {}
    return np.array([numbers.setdefault(root(("id", i)), len(numbers)) for i in df["id"]])


def validation_mask(groups: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Pick a fixed share of question groups for choosing the epoch."""
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(unique)[: round(fraction * len(unique))]
    return np.isin(groups, chosen)


def fold_numbers(groups: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Give every row a fold from 0 to folds-1, keeping each group in one fold."""
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(unique)
    fold_of = {g: i % folds for i, g in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


def encoder_inputs(df: pd.DataFrame, input_type: str) -> dict[str, list]:
    """The two texts the encoder reads: (question or gold answer, generated answer)."""
    return {"a": df[FIRST_TEXT[input_type]].tolist(), "b": df["answer"].tolist()}
