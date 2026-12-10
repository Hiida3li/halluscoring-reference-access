"""The planned runs, the jobs sent to the GPU, and the run folders.

Every run gets a folder <runs_root>/<run name>/ with run.json (settings, git
commit, data fingerprints, epochs, time) and its scores, keyed by row ID only.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from halluscoring.data import (
    TaskData,
    encoder_inputs,
    fold_numbers,
    load_task_data,
    question_groups,
    validation_mask,
)
from halluscoring.settings import REPO_ROOT, Settings, SetupError

ENCODERS = ("camelbert", "arbert", "marbertv2")
TEACHER_SHARE = 0.8  # a teacher fold trains on 4 of 5 folds: used for time estimates


@dataclass(frozen=True)
class RunSpec:
    name: str
    kind: str  # "model", "teacher" (one fold of the KD teacher) or "kd"
    encoder: str
    input: str  # "qa", "nli" or "kd"
    seed: int
    fold: int = 0  # 1 to folds for a teacher run


def plan(settings: Settings) -> list[RunSpec]:
    """All GPU runs, in the order they run. A KD run needs its seed's 5 teacher folds."""
    runs = []
    for seed in settings.training.seeds:
        for encoder in ENCODERS:
            for input_type in ("qa", "nli"):
                runs.append(
                    RunSpec(f"{encoder}-{input_type}-s{seed}", "model", encoder, input_type, seed)
                )
        for fold in range(1, settings.distillation.folds + 1):
            name = f"marbertv2-nli-s{seed}-fold{fold}"
            runs.append(RunSpec(name, "teacher", "marbertv2", "nli", seed, fold))
        runs.append(RunSpec(f"marbertv2-kd-s{seed}", "kd", "marbertv2", "kd", seed))
    return runs


def run_dir(settings: Settings, name: str) -> Path:
    return settings.paths.runs_root / name


def is_done(settings: Settings, name: str) -> bool:
    return (run_dir(settings, name) / "run.json").exists()


def git_commit() -> str:
    """The commit that runs now. Refuses to run with uncommitted code or settings."""

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        raise SetupError("this folder is not a git repository with a commit")
    dirty = git("status", "--porcelain", "--", "src", "configs", "requirements", "pyproject.toml")
    if dirty.stdout.strip():
        raise SetupError(
            "commit your changes first, because each run records its commit:\n" + dirty.stdout
        )
    return head.stdout.strip()


def fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of the rows' IDs, generators and labels, in order."""
    text = "\n".join(
        f"{i}|{g}|{y}" for i, g, y in zip(df["id"], df["generator"], df["label"], strict=True)
    )
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Prepared:
    data: TaskData
    train_part: pd.DataFrame  # training rows minus validation; column "row" = position in train
    val: pd.DataFrame
    train_groups: np.ndarray  # question group of each train_part row


def prepare(settings: Settings) -> Prepared:
    data = load_task_data(settings)
    train = data.train.assign(row=np.arange(len(data.train)))
    groups = question_groups(train)
    t = settings.training
    is_val = validation_mask(groups, t.validation_fraction, t.validation_seed)
    return Prepared(data, train[~is_val].reset_index(drop=True), train[is_val], groups[~is_val])


def data_record(settings: Settings, prepared: Prepared) -> dict:
    return {
        "kit_repo": settings.kit.repo,
        "kit_commit": settings.kit.commit,
        "kit_sha256": settings.kit.sha256,
        "team_labels_sha256": settings.team_labels.sha256,
        "train_rows": len(prepared.train_part),
        "validation_rows": len(prepared.val),
        "train_fingerprint": fingerprint(prepared.train_part),
        "validation_fingerprint": fingerprint(prepared.val),
    }


def _with_labels(df: pd.DataFrame, input_type: str) -> dict:
    return {**encoder_inputs(df, input_type), "label": df["label"].tolist()}


def teacher_folds(settings: Settings, prepared: Prepared, seed: int) -> np.ndarray:
    return fold_numbers(prepared.train_groups, settings.distillation.folds, seed) + 1


def teacher_margins(settings: Settings, prepared: Prepared, seed: int) -> np.ndarray:
    """Out-of-fold teacher margins for every train_part row, from the 5 fold runs."""
    parts = []
    for spec in plan(settings):
        if spec.kind == "teacher" and spec.seed == seed:
            path = run_dir(settings, spec.name) / "oof.csv"
            if not path.exists():
                raise SetupError(f"{spec.name} has not run yet: it is needed for KD seed {seed}")
            parts.append(pd.read_csv(path))
    oof = pd.concat(parts).set_index("row")["margin"]
    rows = prepared.train_part["row"]
    if not rows.isin(oof.index).all() or len(oof) != len(rows):
        raise SetupError(f"teacher folds for seed {seed} do not cover the training rows once each")
    return oof.loc[rows].to_numpy()


def build_job(spec: RunSpec, settings: Settings, prepared: Prepared) -> dict:
    """Everything the GPU function needs for one run: texts, labels and settings."""
    train, val = prepared.train_part, prepared.val
    job = {
        "run": spec.name,
        "model": settings.encoders[spec.encoder],
        "seed": spec.seed,
        "settings": asdict(settings.training),
        "kd": None,
    }
    if spec.kind == "teacher":
        folds = teacher_folds(settings, prepared, spec.seed)
        job["train"] = _with_labels(train[folds != spec.fold], "nli")
        job["score"] = {"oof": encoder_inputs(train[folds == spec.fold], "nli")}
    else:
        job["train"] = _with_labels(train, spec.input)
        job["score"] = {
            "dev": encoder_inputs(prepared.data.dev, spec.input),
            "heldout": encoder_inputs(prepared.data.heldout, spec.input),
        }
    if spec.kind == "kd":
        job["train"]["teacher_margin"] = teacher_margins(settings, prepared, spec.seed).tolist()
        d = settings.distillation
        job["kd"] = {"alpha": d.alpha, "temperature": d.temperature}
    job["val"] = _with_labels(val, "nli" if spec.input == "nli" else "qa")
    return job


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def save_result(spec: RunSpec, result: dict, settings: Settings, prepared: Prepared, commit: str):
    """Write run.json and the scores of one finished run."""
    folder = run_dir(settings, spec.name)
    folder.mkdir(parents=True, exist_ok=True)
    best = result["best_epoch"]
    record = {
        "run": spec.name,
        **{k: v for k, v in asdict(spec).items() if k != "name"},
        "model": result["model"],
        "model_revision": result["model_revision"],
        "git_commit": commit,
        "settings": asdict(settings.training),
        "distillation": asdict(settings.distillation) if spec.kind == "kd" else None,
        "data": data_record(settings, prepared),
        "epochs": result["epochs"],
        "best_epoch": best,
        "best_epoch_rule": "highest validation AUC; the earlier epoch wins a tie",
        "seconds": result["seconds"],
        "estimated_cost_usd": round(result["seconds"] / 3600 * settings.modal.price_per_hour, 3),
        "gpu": result["gpu"],
        "versions": result["versions"],
        "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if spec.kind == "teacher":
        folds = teacher_folds(settings, prepared, spec.seed)
        part = prepared.train_part[folds == spec.fold]
        oof = part[["row", "id", "generator"]].assign(margin=result["margins"]["oof"][best - 1])
        oof.to_csv(folder / "oof.csv", index=False)
    else:
        if spec.kind == "kd":
            margin = teacher_margins(settings, prepared, spec.seed)
            labels = prepared.train_part["label"]
            record["teacher_oof_auc"] = float(roc_auc_score(labels, margin))
            record["teacher_runs"] = [
                s.name for s in plan(settings) if s.kind == "teacher" and s.seed == spec.seed
            ]
        write_scores(folder, prepared.data, result["margins"], best)
    (folder / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def write_scores(folder: Path, data: TaskData, margin_sets: dict, best: int | None) -> None:
    """scores.csv: split, id, generator, prob (best epoch) and prob_e1, prob_e2, ... if any."""
    tables = []
    for split, df in (("dev", data.dev), ("heldout", data.heldout)):
        table = df[["id", "generator"]].copy()
        table.insert(0, "split", split)
        per_epoch = margin_sets[split]
        if best is None:  # a baseline: one score, no epochs
            table["prob"] = np.asarray(per_epoch, dtype=np.float64)
        else:
            table["prob"] = sigmoid(per_epoch[best - 1])
            for epoch, margin in enumerate(per_epoch, start=1):
                table[f"prob_e{epoch}"] = sigmoid(margin)
        tables.append(table)
    pd.concat(tables).to_csv(folder / "scores.csv", index=False, float_format="%.6f")


def estimate_seconds(settings: Settings, pending: list[RunSpec]) -> float | None:
    """Time for the pending runs, from the mean time of finished full-size runs."""
    times = []
    for spec in plan(settings):
        path = run_dir(settings, spec.name) / "run.json"
        if spec.kind != "teacher" and path.exists():
            times.append(json.loads(path.read_text())["seconds"])
    if not times:
        return None
    mean = float(np.mean(times))
    return sum(mean * (TEACHER_SHARE if s.kind == "teacher" else 1.0) for s in pending)


def run_on_modal(specs: list[RunSpec], settings: Settings, log=print) -> None:
    """Run the given specs one after another on a Modal GPU and save each result."""
    commit = git_commit()
    prepared = prepare(settings)
    os.environ.setdefault("MODAL_PROFILE", settings.modal.profile)
    import modal

    from halluscoring import remote

    with modal.enable_output(), remote.app.run():
        for spec in specs:
            log(f"\n{spec.name}: starting")
            result = remote.fine_tune.remote(build_job(spec, settings, prepared))
            save_result(spec, result, settings, prepared, commit)
            cost = result["seconds"] / 3600 * settings.modal.price_per_hour
            log(f"{spec.name}: done in {result['seconds'] / 60:.1f} min, about ${cost:.2f}")


def run_baselines(settings: Settings, log=print) -> None:
    """Fit the two CPU baselines on the training rows and score dev and held-out."""
    from halluscoring.baselines import BASELINES, baseline_scores

    commit = git_commit()
    prepared = prepare(settings)
    data = prepared.data
    for name, input_type in BASELINES.items():
        started = time.time()
        scores = {
            split: baseline_scores(name, prepared.train_part, df)
            for split, df in (("dev", data.dev), ("heldout", data.heldout))
        }
        folder = run_dir(settings, name)
        folder.mkdir(parents=True, exist_ok=True)
        write_scores(folder, data, scores, None)
        record = {
            "run": name,
            "kind": "baseline",
            "input": input_type,
            "git_commit": commit,
            "data": data_record(settings, prepared),
            "seconds": round(time.time() - started, 1),
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (folder / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        log(f"{name}: done in {record['seconds']} s")
