"""Collect finished runs into results/ and build the README results section.

Every number in the results section is computed from files committed in
results/: the predictions (scores keyed by row ID), the run records and the
published Table 2. `report --check` computes everything again and compares.
"""

from __future__ import annotations

import json
import shutil
from io import StringIO

import numpy as np
import pandas as pd

from halluscoring.baselines import BASELINES
from halluscoring.data import load_task_data
from halluscoring.runs import plan, run_dir
from halluscoring.scoring import (
    SPLITS,
    align,
    label_table,
    metrics,
    paired_difference,
    resample_rows,
    split_rows,
)
from halluscoring.settings import REPO_ROOT, Settings, SetupError

RESULTS = REPO_ROOT / "results"
README = REPO_ROOT / "README.md"
START = "<!-- results:start"
END = "<!-- results:end -->"

# key: (paper experiment, name, group)
MODELS = {
    "baseline-tfidf-lr": ("-", "TF-IDF logistic regression (CPU baseline)", "free"),
    "camelbert-qa": ("E03", "CAMeLBERT QA", "free"),
    "arbert-qa": ("E02", "ARBERT QA", "free"),
    "marbertv2-qa": ("E01", "MARBERTv2 QA", "free"),
    "marbertv2-kd": ("E06", "MARBERTv2 KD", "free"),
    "baseline-chargram-sim": ("-", "Character n-gram similarity (CPU baseline)", "aware"),
    "arbert-nli": ("E04", "ARBERT NLI", "aware"),
    "marbertv2-nli": ("E05", "MARBERTv2 NLI", "aware"),
    "camelbert-nli": ("new", "CAMeLBERT NLI (new, not in the paper)", "aware"),
}
GROUPS = {
    "free": "Reference-free: question + generated answer",
    "aware": "Reference-aware: gold answer + generated answer",
}
COMPARISONS = [
    ("CAMeLBERT: NLI - QA", "camelbert-qa", "camelbert-nli"),
    ("ARBERT: NLI - QA", "arbert-qa", "arbert-nli"),
    ("MARBERTv2: NLI - QA", "marbertv2-qa", "marbertv2-nli"),
    ("MARBERTv2: KD - QA", "marbertv2-qa", "marbertv2-kd"),
]
COMPARISON_COLUMNS = [
    "comparison",
    "split",
    "runs_a",
    "runs_b",
    "auc_difference",
    "ci_low",
    "ci_high",
    "resamples",
    "seed",
]
SELECTION_COLUMNS = [
    "run",
    "model",
    "seed",
    "epoch_by_validation",
    "epoch_by_clean_dev",
    "clean_auc_by_validation",
    "clean_auc_by_clean_dev",
]


def model_key(run: str) -> str:
    return run if run in BASELINES else run.rsplit("-s", 1)[0]


def collect(settings: Settings, log=print) -> None:
    """Copy finished runs into results/: scores to predictions/, records to runs/."""
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    names = [s.name for s in plan(settings)] + list(BASELINES)
    copied = 0
    for name in names:
        folder = run_dir(settings, name)
        if not (folder / "run.json").exists():
            continue
        shutil.copyfile(folder / "run.json", RESULTS / "runs" / f"{name}.json")
        if (folder / "scores.csv").exists():
            shutil.copyfile(folder / "scores.csv", RESULTS / "predictions" / f"{name}.csv")
        copied += 1
    log(f"collected {copied} of {len(names)} runs into results/")


def _csv(df: pd.DataFrame) -> str:
    """10 decimals, so the README's 4 decimals are rounded once, from the full value."""
    buffer = StringIO()
    df.to_csv(buffer, index=False, float_format="%.10f", lineterminator="\n")
    return buffer.getvalue()


def compute_tables(settings: Settings) -> dict[str, str]:
    """All result tables as CSV text, computed from results/predictions/ and local labels."""
    labels = label_table(load_task_data(settings, with_team_labels=False))
    rows = split_rows(labels)
    y = labels["label"].to_numpy()
    threshold = settings.scoring.threshold
    predictions = {}
    for path in sorted((RESULTS / "predictions").glob("*.csv")):
        predictions[path.stem] = align(pd.read_csv(path, dtype={"id": str}), labels, path.name)
    if not predictions:
        raise SetupError("no finished runs in results/predictions/: run `report` after a run")

    per_run, selection = [], []
    for run, scores in predictions.items():
        record = json.loads((RESULTS / "runs" / f"{run}.json").read_text())
        p = scores["prob"].to_numpy()
        for split in SPLITS:
            r = rows[split]
            per_run.append(
                {
                    "run": run,
                    "model": model_key(run),
                    "seed": record.get("seed", ""),
                    "split": split,
                    "best_epoch": record.get("best_epoch", ""),
                    **metrics(y[r], p[r], threshold),
                }
            )
        epochs = [c for c in scores.columns if c.startswith("prob_e")]
        if epochs:
            clean = rows["clean_dev"]
            by_epoch = [
                metrics(y[clean], scores[c].to_numpy()[clean], threshold)["auc"] for c in epochs
            ]
            selection.append(
                {
                    "run": run,
                    "model": model_key(run),
                    "seed": record["seed"],
                    "epoch_by_validation": record["best_epoch"],
                    "epoch_by_clean_dev": int(np.argmax(by_epoch)) + 1,
                    "clean_auc_by_validation": by_epoch[record["best_epoch"] - 1],
                    "clean_auc_by_clean_dev": max(by_epoch),
                }
            )
    per_run = pd.DataFrame(per_run)

    summary = []
    for (model, split), group in per_run.groupby(["model", "split"], sort=False):
        row = {"model": model, "split": split, "runs": len(group)}
        for m in ("auc", "f1_macro", "auc_pr"):
            row[f"{m}_mean"] = group[m].mean()
            row[f"{m}_sd"] = group[m].std(ddof=1) if len(group) > 1 else np.nan
        summary.append(row)

    comparisons = []
    s = settings.scoring
    for split in SPLITS:
        r = rows[split]
        resamples = resample_rows(len(r), s.bootstrap_resamples, s.bootstrap_seed)
        for name, a, b in COMPARISONS:
            runs_a = [p["prob"].to_numpy()[r] for k, p in predictions.items() if model_key(k) == a]
            runs_b = [p["prob"].to_numpy()[r] for k, p in predictions.items() if model_key(k) == b]
            if not runs_a or not runs_b:
                continue
            diff, low, high = paired_difference(y[r], runs_a, runs_b, resamples)
            comparisons.append(
                {
                    "comparison": name,
                    "split": split,
                    "runs_a": len(runs_a),
                    "runs_b": len(runs_b),
                    "auc_difference": diff,
                    "ci_low": low,
                    "ci_high": high,
                    "resamples": s.bootstrap_resamples,
                    "seed": s.bootstrap_seed,
                }
            )
    return {
        "metrics_per_run.csv": _csv(per_run),
        "metrics_summary.csv": _csv(pd.DataFrame(summary)),
        "comparisons.csv": _csv(pd.DataFrame(comparisons, columns=COMPARISON_COLUMNS)),
        "epoch_selection.csv": _csv(pd.DataFrame(selection, columns=SELECTION_COLUMNS)),
    }


def _mean_sd(row: pd.Series, metric: str) -> str:
    mean, sd = row[f"{metric}_mean"], row[f"{metric}_sd"]
    if pd.isna(sd):
        return f"{mean:.4f} (1 run)"
    return f"{mean:.4f} ± {sd:.4f}"


def _published(value) -> str:
    return "-" if pd.isna(value) else f"{value:.4f}"


def render_block(tables: dict[str, str]) -> str:
    """The README results section, from the result tables and committed files."""
    summary = pd.read_csv(StringIO(tables["metrics_summary.csv"]))
    comparisons = pd.read_csv(StringIO(tables["comparisons.csv"]))
    selection = pd.read_csv(StringIO(tables["epoch_selection.csv"]))
    published = pd.read_csv(RESULTS / "published_table2.csv").set_index("key")
    cell = {(r.model, r.split): r for r in summary.itertuples(index=False)}

    lines = [
        "ROC-AUC, mean ± standard deviation over the seeds of each run. "
        '"Paper" is the published Table 2 (one run, seed 42).',
        "",
        "| Run | Paper ID | Full dev: paper | Full dev: new | Clean dev: paper | Clean dev: new "
        "| Held-out: paper | Held-out: new |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for group, title in GROUPS.items():
        lines.append(f"| **{title}** | | | | | | | |")
        for key, (paper_id, name, g) in MODELS.items():
            if g != group:
                continue
            row = [name, paper_id]
            for split in SPLITS:
                row.append(_published(published[split].get(key)))
                r = cell.get((key, split))
                row.append("not run yet" if r is None else _mean_sd(pd.Series(r._asdict()), "auc"))
            lines.append("| " + " | ".join(row) + " |")
    ref = published.loc["camelbert-nli-s02"]
    lines += [
        "",
        f"For reference only: the paper reports {ref['clean_dev']:.4f} clean-dev ROC-AUC for "
        "CAMeLBERT NLI (run S02). That number comes from the official-system ablation by another "
        "team member, with different settings, so it is not part of E01-E06 and is not compared "
        "with the new run above.",
        "",
        "**Other metrics** (mean ± sd; F1-macro at the fixed 0.5 threshold of the template):",
        "",
        "| Run | F1 full dev | F1 clean dev | F1 held-out | AUC-PR full dev | AUC-PR clean dev "
        "| AUC-PR held-out |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, (_, name, _) in MODELS.items():
        if (key, "full_dev") not in cell:
            continue
        row = [name]
        for metric in ("f1_macro", "auc_pr"):
            for split in SPLITS:
                row.append(_mean_sd(pd.Series(cell[(key, split)]._asdict()), metric))
        lines.append("| " + " | ".join(row) + " |")

    if len(comparisons):
        lines += [
            "",
            "**Differences** in mean ROC-AUC, with paired bootstrap 95% intervals "
            "(resampled rows, the same resamples for every run):",
            "",
            "| Comparison | Full dev | Clean dev | Held-out |",
            "|---|---|---|---|",
        ]
        for name, group in comparisons.groupby("comparison", sort=False):
            by_split = group.set_index("split")
            row = [name]
            for split in SPLITS:
                c = by_split.loc[split]
                row.append(f"{c.auc_difference:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]")
            lines.append("| " + " | ".join(row) + " |")
        c = comparisons.iloc[0]
        lines += ["", f"Bootstrap: {c.resamples:,} resamples, seed {c.seed}, numpy default_rng."]

    if len(selection):
        by_val = selection.groupby("model", sort=False)["clean_auc_by_validation"].mean()
        by_clean = selection.groupby("model", sort=False)["clean_auc_by_clean_dev"].mean()
        lines += [
            "",
            "**Choosing the epoch on clean dev** (the old way) against choosing it on validation "
            "(mean clean-dev ROC-AUC over seeds, from the same runs):",
            "",
            "| Run | Epoch chosen on validation | Epoch chosen on clean dev | Difference |",
            "|---|---|---|---|",
        ]
        for key, (_, name, _) in MODELS.items():
            if key in by_val.index:
                a, b = by_val[key], by_clean[key]
                lines.append(f"| {name} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")

    gpu = [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob("*.json"))]
    gpu = [r for r in gpu if "gpu" in r]
    if gpu:
        hours = sum(r["seconds"] for r in gpu) / 3600
        cost = sum(r["estimated_cost_usd"] for r in gpu)
        gpus = ", ".join(sorted({r["gpu"] for r in gpu}))
        lines += [
            "",
            f"Compute: {len(gpu)} GPU runs ({gpus}), {hours:.1f} GPU hours in total, "
            f"estimated cost ${cost:.2f} (from `results/runs/`; Modal's bill is the exact figure).",
        ]
    return "\n".join(lines)


def replace_block(readme: str, block: str) -> str:
    start = readme.index(START)
    start = readme.index("\n", start) + 1
    end = readme.index(END)
    return readme[:start] + block + "\n" + readme[end:]


def write_report(settings: Settings, log=print) -> None:
    collect(settings, log)
    tables = compute_tables(settings)
    for name, text in tables.items():
        (RESULTS / name).write_text(text)
    README.write_text(replace_block(README.read_text(), render_block(tables)))
    log("wrote results/*.csv and the results section of README.md")


def check_report(settings: Settings, log=print) -> bool:
    """Compute every table again from results/predictions/ and compare with the committed files."""
    tables = compute_tables(settings)
    differ = [
        name
        for name, text in tables.items()
        if not (RESULTS / name).exists() or (RESULTS / name).read_text() != text
    ]
    if README.read_text() != replace_block(README.read_text(), render_block(tables)):
        differ.append("README.md")
    runs = len(list((RESULTS / "predictions").glob("*.csv")))
    if differ:
        log("differ: " + ", ".join(differ))
        return False
    log(f"ok: {runs} prediction files; every table and the README results match")
    return True
