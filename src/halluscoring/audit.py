"""Count what is in the data and write docs/data_audit.md.

Every number in that file is computed here from the pinned kit files and the
team's review file. Run `python -m halluscoring audit` to write it again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from halluscoring.data import (
    FIRST_TEXT,
    REVIEW_EXTRA,
    TaskData,
    question_groups,
    validation_mask,
)
from halluscoring.settings import REPO_ROOT, Settings

AUDIT_FILE = REPO_ROOT / "docs" / "data_audit.md"
FANAR_9B = "QCRI/Fanar-1-9B-Instruct"


def _pairs(df: pd.DataFrame, cols: list[str]) -> set[tuple]:
    return set(map(tuple, df[cols].to_numpy().tolist()))


def count(data: TaskData, settings: Settings) -> dict:
    """All numbers of the audit, except token lengths."""
    tr, dev, ho, train = data.official_train, data.dev, data.heldout, data.train
    n: dict = {}
    n["train_rows"], n["train_ids"] = len(tr), tr["id"].nunique()
    n["train_questions"] = tr["question"].nunique()
    per_text = tr.groupby("question")["id"].nunique()
    n["texts_with_two_ids"] = int((per_text > 1).sum())
    n["train_positive"] = tr["label"].mean()
    n["train_generators"] = tr["generator"].value_counts().to_dict()
    fanar = tr[tr["generator"] == FANAR_9B]
    others = tr[tr["generator"] != FANAR_9B]
    n["fanar_rows"], n["fanar_questions"] = len(fanar), fanar["question"].nunique()
    n["other_rows"], n["other_ids"] = len(others), others["id"].nunique()
    n["other_generators"] = others["generator"].nunique()
    n["blocks_share_questions"] = len(set(fanar["question"]) & set(others["question"]))

    train_q = set(tr["question"])
    on_train_q = dev["question"].isin(train_q)
    n["dev_rows"], n["dev_questions"] = len(dev), dev["question"].nunique()
    n["dev_shared_questions"] = dev.loc[on_train_q, "question"].nunique()
    n["dev_rows_on_shared"] = int(on_train_q.sum())
    full_key = ["question", "generator", "answer"]
    copies = dev.merge(
        tr[full_key + ["label"]].drop_duplicates(full_key), on=full_key, suffixes=("", "_train")
    )
    n["dev_exact_copies"] = len(copies)
    n["dev_copies_same_label"] = int((copies["label"] == copies["label_train"]).sum())
    n["clean_rows"] = int((~on_train_q).sum())
    n["clean_generators"] = dev.loc[~on_train_q, "generator"].value_counts().to_dict()
    n["shared_generators"] = dev.loc[on_train_q, "generator"].value_counts().to_dict()
    n["dev_positive"], n["clean_positive"] = (
        dev["label"].mean(),
        dev.loc[~on_train_q, "label"].mean(),
    )

    n["ho_rows"], n["ho_questions"] = len(ho), ho["question"].nunique()
    n["ho_generators"] = ho["generator"].value_counts().to_dict()
    n["ho_generators_in_train"] = len(set(ho["generator"]) & set(tr["generator"]))
    n["ho_questions_in_train"] = len(set(ho["question"]) & train_q)
    n["ho_same_as_dev_shared"] = set(ho["question"]) == set(dev.loc[on_train_q, "question"])
    train_pairs = _pairs(tr, ["question", "answer"])
    same_answer = ho[[p in train_pairs for p in zip(ho["question"], ho["answer"], strict=True)]]
    n["ho_answer_copies"] = len(same_answer)
    n["ho_copy_max_chars"] = int(same_answer["answer"].str.len().max()) if len(same_answer) else 0
    n["ho_positive"] = ho["label"].mean()

    if train is not None:
        c = data.corrections
        n.update({f"team_{k}": v for k, v in c.__dict__.items()})
        n["team_relabelled_on_shared"] = _relabelled_on_shared(tr, train, set(dev["question"]))
        extra = train[train["source"] == "review_extra"]
        official = train[train["source"] == "official"]
        pair = extra.merge(official, on=["id", "answer"], suffixes=("", "_old"))
        n["extra_same_answer"] = len(pair)
        n["extra_new_question"] = int((pair["question"] != pair["question_old"]).sum())
        n["extra_new_gold"] = int((pair["gold_answer"] != pair["gold_answer_old"]).sum())
        n["extra_label_differs"] = int((pair["label"] != pair["label_old"]).sum())
        n["extra_generator"] = sorted(pair["generator_old"].unique())
        groups = question_groups(train)
        t = settings.training
        is_val = validation_mask(groups, t.validation_fraction, t.validation_seed)
        n["groups"] = len(np.unique(groups))
        n["val_groups"], n["val_rows"] = len(np.unique(groups[is_val])), int(is_val.sum())
        n["train_part_rows"] = int((~is_val).sum())
        n["val_positive"] = train.loc[is_val, "label"].mean()
        shared = set(dev.loc[on_train_q, "question"])
        val_shared = set(train.loc[is_val, "question"]) & shared
        n["val_shared_questions"] = len(val_shared)
        n["val_shared_dev_rows"] = int(dev["question"].isin(val_shared).sum())

    for name, df in (("train", tr), ("dev", dev), ("heldout", ho)):
        n[f"{name}_answer_chars"] = _median_p95(df["answer"].str.len())
        n[f"{name}_gold_chars"] = _median_p95(df["gold_answer"].str.len())
    return n


def _relabelled_on_shared(official: pd.DataFrame, train: pd.DataFrame, dev_q: set) -> int:
    part = train[train["source"] == "official"].reset_index(drop=True)
    changed = part["label"].to_numpy() != official["label"].to_numpy()
    return int((changed & official["question"].isin(dev_q).to_numpy()).sum())


def _median_p95(values: pd.Series) -> tuple[int, int]:
    return int(values.median()), int(values.quantile(0.95))


def token_lengths(data: TaskData, settings: Settings, log=print) -> list[dict]:
    """Input length in tokens, per encoder, input type and split. Downloads the tokenizers only."""
    from transformers import AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()
    clean = data.dev[data.clean_mask]
    splits = {
        "train": data.official_train,
        "dev": data.dev,
        "clean dev": clean,
        "held-out": data.heldout,
    }
    rows = []
    for encoder, hf_name in settings.encoders.items():
        log(f"tokenizer {hf_name}")
        tokenizer = AutoTokenizer.from_pretrained(hf_name)
        for input_type in ("qa", "nli"):
            for split, df in splits.items():
                enc = tokenizer(df[FIRST_TEXT[input_type]].tolist(), df["answer"].tolist())
                lengths = np.array([len(ids) for ids in enc["input_ids"]])
                rows.append(
                    {
                        "encoder": encoder,
                        "input": input_type.upper(),
                        "split": split,
                        "rows": len(df),
                        "median": int(np.median(lengths)),
                        "p95": int(np.percentile(lengths, 95)),
                        "max": int(lengths.max()),
                        "over_256": int((lengths > 256).sum()),
                        "over_512": int((lengths > 512).sum()),
                    }
                )
    return rows


def _dist(counts: dict) -> str:
    return ", ".join(f"{name} {value:,}" for name, value in counts.items())


def render(n: dict, tokens: list[dict], settings: Settings) -> str:
    kit = settings.kit
    t = settings.training
    lines = [
        "# Data audit",
        "",
        "Written by `python -m halluscoring audit` from the public starter kit "
        f"([{kit.repo}](https://github.com/{kit.repo}), commit `{kit.commit[:12]}`) and the "
        "team's review file. Do not edit it by hand: run the command again.",
        "",
        "## Files",
        "",
        "| File | SHA-256 (first 16) |",
        "|---|---|",
    ]
    for name, digest in kit.sha256.items():
        lines.append(f"| `{name}` | `{digest[:16]}` |")
    same = kit.sha256[kit.task12_train] == kit.sha256[kit.train]
    lines += [
        f"| team review file (not public) | `{settings.team_labels.sha256[:16]}` |",
        "",
        "`task1.2_train.xlsx` is "
        + ("byte-for-byte the same file as" if same else "not the same file as")
        + " `task1.1_train.xlsx`.",
        "",
        "## Training file",
        "",
        f"- {n['train_rows']:,} rows, {n['train_ids']:,} IDs, {n['train_questions']:,} different "
        f"question texts. {n['texts_with_two_ids']} question texts appear under two IDs each.",
        f"- Share labelled hallucinated: {n['train_positive']:.3f}.",
        f"- Rows per generator: {_dist(n['train_generators'])}.",
        f"- Two blocks ({n['blocks_share_questions']} questions in both): `{FANAR_9B}` answered "
        f"{n['fanar_questions']:,} questions once each ({n['fanar_rows']:,} rows), and the other "
        f"{n['other_generators']} generators all answered the same {n['other_ids']:,} IDs "
        f"({n['other_rows']:,} rows).",
        "",
        "## Dev file and clean dev",
        "",
        f"- {n['dev_rows']:,} rows on {n['dev_questions']:,} questions.",
        f"- {n['dev_shared_questions']} dev questions are also in the training file. They cover "
        f"{n['dev_rows_on_shared']} dev rows, and {n['dev_exact_copies']} of these rows are "
        "exact copies of training rows (same question, generator and answer). "
        f"{n['dev_copies_same_label']} of them have the same label as their training copy.",
        f"- Clean dev is the other {n['clean_rows']} rows. Their generators: "
        f"{_dist(n['clean_generators'])}. The {n['dev_rows_on_shared']} copied rows come from: "
        f"{_dist(n['shared_generators'])}.",
        f"- Share hallucinated: full dev {n['dev_positive']:.3f}, "
        f"clean dev {n['clean_positive']:.3f}.",
        "",
        "So clean dev measures unseen questions for one generator only, and the gap between full "
        "dev and clean dev mixes two things: rows the model has already seen, and a change of "
        "generator.",
        "",
        "## Held-out file (task1.2 dev)",
        "",
        f"- {n['ho_rows']} rows on {n['ho_questions']} questions. Generators: "
        f"{_dist(n['ho_generators'])}; {n['ho_generators_in_train']} of them are in training.",
        f"- {n['ho_questions_in_train']} of the {n['ho_questions']} questions are in the training "
        "file, answered there by other generators. "
        + (
            "They are the same questions that dev shares with training."
            if n["ho_same_as_dev_shared"]
            else ""
        ),
        f"- {n['ho_answer_copies']} of the {n['ho_rows']} answers are word-for-word the same as a "
        f"training answer to the same question (all short: at most {n['ho_copy_max_chars']} "
        "characters).",
        f"- Share hallucinated: {n['ho_positive']:.3f}.",
        "",
        "So the held-out split tests unseen generators on seen questions. The paper says this "
        "split is grouped by question with no question overlap; the released files do not match "
        "that, and this repository describes it as it is.",
    ]
    if "team_relabelled" in n:
        lines += [
            "",
            "## Team labels: the 4,713-row training set",
            "",
            f"The published E01-E06 runs trained on {n['team_total_rows']:,} rows: the "
            f"{n['team_official_rows']:,} official rows with the team's corrections, plus "
            f"{n['team_extra_rows']} added rows. The paper text says {n['team_official_rows']:,}.",
            "",
            f"- The review file has {n['team_review_rows']:,} rows. Matched by question and answer "
            f"text, they cover {n['team_matched_rows']:,} official rows (some answers repeat "
            "across generators).",
            f"- {n['team_relabelled']} labels change: {n['team_one_to_zero']} from 1 to 0 and "
            f"{n['team_zero_to_one']} from 0 to 1. On questions that dev shares with training: "
            f"{n['team_relabelled_on_shared']} of these rows; there the training label now "
            "differs from the label of the same row in dev.",
            f"- {n['team_extra_rows']} review rows match no official row. Each has the same ID "
            f"and the same answer as an official row ({n['extra_same_answer']} of "
            f"{n['team_extra_rows']}), but the team edited its question text "
            f"({n['extra_new_question']} of {n['team_extra_rows']}) and, in "
            f"{n['extra_new_gold']}, its gold answer. All are `{', '.join(n['extra_generator'])}` "
            "rows. The original notebook added them as new rows instead of replacing the old "
            f"ones: {n['team_official_rows']:,} + {n['team_extra_rows']} = "
            f"{n['team_total_rows']:,}. They are not label corrections. In "
            f"{n['extra_label_differs']} of the {n['team_extra_rows']} pairs the old row and the "
            "added row have different labels. This repository keeps the 4,713 rows unchanged, "
            f"so that it trains on the same data as the paper; the added rows are named "
            f"`{REVIEW_EXTRA}`.",
            "",
            "## Validation split",
            "",
            f"Rows that share an ID or a question text form one group: {n['groups']:,} groups. "
            f"{t.validation_fraction:.0%} of the groups (seed {t.validation_seed}) are the "
            f"validation set: {n['val_groups']:,} groups, {n['val_rows']:,} rows, share "
            f"hallucinated {n['val_positive']:.3f}. Every model trains on the other "
            f"{n['train_part_rows']:,} rows and chooses its epoch on validation only.",
            "",
            f"{n['val_shared_questions']} of the {n['dev_shared_questions']} questions that dev "
            "shares with training fall in validation, so the models do not train on them: "
            f"{n['val_shared_dev_rows']} of the {n['dev_rows_on_shared']} copied dev rows are "
            "not copies of rows the models train on.",
        ]
    lines += [
        "",
        "## Lengths",
        "",
        "Characters, median / 95th percentile:",
        "",
        "| Split | Generated answer | Gold answer |",
        "|---|---|---|",
    ]
    for name, label in (("train", "Training"), ("dev", "Dev"), ("heldout", "Held-out")):
        a, g = n[f"{name}_answer_chars"], n[f"{name}_gold_chars"]
        lines.append(f"| {label} | {a[0]} / {a[1]} | {g[0]} / {g[1]} |")
    if tokens:
        lines += [
            "",
            "Tokens of the encoder input, with [CLS] and [SEP] (QA: question + answer; NLI: gold "
            "answer + answer). The old notebook cut inputs at 256 tokens; the submission template "
            "and this repository cut at 512.",
            "",
            "| Encoder | Input | Split | Rows | Median | 95th pct | Max | Over 256 | Over 512 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in tokens:
            lines.append(
                f"| {r['encoder']} | {r['input']} | {r['split']} | {r['rows']:,} | {r['median']} | "
                f"{r['p95']} | {r['max']} | {r['over_256']} | {r['over_512']} |"
            )
    return "\n".join(lines) + "\n"
