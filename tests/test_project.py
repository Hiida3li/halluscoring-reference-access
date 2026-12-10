"""Settings, the run plan, the README section and what git tracks."""

import subprocess

import pandas as pd
import pytest

from halluscoring.audit import count, render
from halluscoring.report import END, RESULTS, START, model_key, replace_block
from halluscoring.runs import plan
from halluscoring.settings import CONFIG_FILE, REPO_ROOT, SetupError, load_settings


def test_settings_load_and_plan_has_every_run():
    settings = load_settings()
    runs = plan(settings)
    names = [r.name for r in runs]
    assert len(names) == len(set(names)) == 36  # 18 models, 15 teacher folds, 3 KD
    for seed in settings.training.seeds:
        kd = names.index(f"marbertv2-kd-s{seed}")
        assert all(names.index(f"marbertv2-nli-s{seed}-fold{k}") < kd for k in range(1, 6))


def test_unknown_setting_stops(tmp_path):
    bad = tmp_path / "experiments.toml"
    bad.write_text(CONFIG_FILE.read_text().replace("epochs = 4", "epochs = 4\nepoch = 4"))
    with pytest.raises(SetupError, match="unknown"):
        load_settings(bad)


def test_model_keys():
    assert model_key("marbertv2-kd-s43") == "marbertv2-kd"
    assert model_key("baseline-tfidf-lr") == "baseline-tfidf-lr"


def test_readme_block_is_replaced_between_markers():
    text = f"intro\n{START} note -->\nold\n{END}\nend\n"
    assert replace_block(text, "new") == f"intro\n{START} note -->\nnew\n{END}\nend\n"


def test_published_table_has_the_rows_the_readme_needs():
    published = pd.read_csv(RESULTS / "published_table2.csv").set_index("key")
    needed = ["camelbert-qa", "arbert-qa", "marbertv2-qa", "marbertv2-kd", "arbert-nli"]
    assert set(needed + ["marbertv2-nli", "camelbert-scored", "camelbert-nli-s02"]) <= set(
        published.index
    )


def test_audit_counts_on_invented_data(toy):
    n = count(toy, load_settings())
    assert (n["dev_rows_on_shared"], n["dev_exact_copies"], n["clean_rows"]) == (1, 1, 2)
    assert (n["ho_questions_in_train"], n["ho_answer_copies"]) == (1, 1)
    assert (n["team_extra_rows"], n["extra_new_question"], n["extra_label_differs"]) == (1, 1, 1)
    assert "# Data audit" in render(n, [], load_settings())


def test_git_tracks_no_data_weights_or_secrets():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.split()
    if not tracked:
        pytest.skip("not a git repository yet")
    banned = (".xlsx", ".xls", ".zip", ".tar", ".gz", ".safetensors", ".bin", ".pt", ".env")
    assert not [f for f in tracked if f.endswith(banned) or f.split("/")[-1] == ".env"]
    assert not [f for f in tracked if f.endswith(".csv") and not f.startswith("results/")]
