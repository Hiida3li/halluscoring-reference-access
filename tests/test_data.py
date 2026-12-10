import numpy as np
import pandas as pd

from halluscoring.data import (
    REVIEW_EXTRA,
    encoder_inputs,
    fold_numbers,
    question_groups,
    read_kit_file,
    validation_mask,
)


def test_team_labels_relabel_and_add_rows(toy):
    c = toy.corrections
    assert (c.official_rows, c.matched_rows, c.relabelled, c.extra_rows) == (5, 2, 1, 1)
    assert (c.one_to_zero, c.zero_to_one, c.total_rows) == (1, 0, 6)
    train = toy.train
    assert train.loc[0, "label"] == 0  # corrected
    assert train.loc[3, "label"] == 0  # the old row of the edited question stays
    added = train.iloc[-1]
    assert (added["generator"], added["source"], added["label"]) == (
        REVIEW_EXTRA,
        "review_extra",
        1,
    )


def test_clean_dev_is_dev_rows_on_unseen_questions(toy):
    assert toy.clean_mask.tolist() == [False, True, True]


def test_groups_join_rows_that_share_an_id_or_a_question():
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c", "c", "d"],
            "question": ["same", "same", "x", "x edited", "y"],
        }
    )
    groups = question_groups(df)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert len(set(groups.tolist())) == 3


def test_validation_keeps_groups_whole_and_is_repeatable():
    groups = np.repeat(np.arange(200), np.random.default_rng(0).integers(1, 6, 200))
    mask = validation_mask(groups, 0.1, seed=7)
    for g in np.unique(groups):
        assert len(set(mask[groups == g])) == 1
    assert len(np.unique(groups[mask])) == 20
    assert (mask == validation_mask(groups, 0.1, seed=7)).all()


def test_folds_cover_every_row_and_keep_groups_whole():
    groups = np.repeat(np.arange(50), 3)
    folds = fold_numbers(groups, 5, seed=42)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    for g in np.unique(groups):
        assert len(set(folds[groups == g])) == 1


def test_encoder_inputs_pick_the_first_text(toy):
    assert encoder_inputs(toy.dev, "qa")["a"][1] == "q five"
    assert encoder_inputs(toy.dev, "nli")["a"][1] == "g five"
    assert encoder_inputs(toy.dev, "kd")["b"][1] == "a five"


def test_read_kit_file_renames_and_strips(tmp_path):
    path = tmp_path / "kit.xlsx"
    pd.DataFrame(
        {
            "ID": [7],
            "Question": [" q "],
            "Gold Answer": ["g "],
            "Generator_model": ["m"],
            "Generated_answer": [" a"],
            "Label": [1],
        }
    ).to_excel(path, index=False)
    df = read_kit_file(path)
    assert df.iloc[0].tolist() == ["7", "q", "g", "m", "a", 1]
