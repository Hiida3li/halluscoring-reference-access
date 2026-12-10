import numpy as np

from halluscoring.baselines import BASELINES, baseline_scores, chargram_scores


def test_both_baselines_give_one_probability_per_row(toy):
    for name in BASELINES:
        scores = baseline_scores(name, toy.train, toy.dev)
        assert scores.shape == (len(toy.dev),)
        assert np.all((scores >= 0) & (scores <= 1))


def test_answer_equal_to_gold_scores_zero(toy):
    same = toy.dev.assign(answer=toy.dev["gold_answer"])
    assert np.allclose(chargram_scores(toy.train, same), 0.0)
