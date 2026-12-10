"""Small invented data for the tests. No real task text is used."""

import pandas as pd
import pytest

from halluscoring.data import TaskData, apply_team_labels

COLUMNS = ["id", "question", "gold_answer", "generator", "answer", "label"]
FANAR = "QCRI/Fanar-1-9B-Instruct"


def table(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def toy() -> TaskData:
    official = table(
        [
            ["1", "q one", "g one", FANAR, "a one", 1],
            ["2", "q two", "g two", "Allam", "a two", 0],
            ["2", "q two", "g two", "Fanar", "a two b", 1],
            ["3", "q three", "g three", FANAR, "a three", 0],
            ["4", "q four", "g four", FANAR, "a four", 1],
        ]
    )
    reviews = pd.DataFrame(
        [
            ["1", "q one", "g one", "a one", 0],  # label 1 -> 0
            ["2", "q two", "g two", "a two", 0],  # same label
            ["3", "q three edited", "g three edited", "a three", 1],  # edited question: added
        ],
        columns=["id", "question", "gold_answer", "answer", "label"],
    )
    dev = table(
        [
            ["2", "q two", "g two", "Allam", "a two", 0],  # exact copy of a training row
            ["5", "q five", "g five", FANAR, "a five", 1],
            ["6", "q six", "g six", FANAR, "a six", 0],
        ]
    )
    heldout = table(
        [
            ["2", "q two", "g two", "Model 1", "a two", 1],
            ["2", "q two", "g two", "Model 2", "other", 0],
        ]
    )
    train, summary = apply_team_labels(official, reviews)
    return TaskData(official, dev, heldout, train, summary)
