import numpy as np
from sklearn.metrics import roc_auc_score

from halluscoring.scoring import bootstrap_auc, metrics, paired_difference, resample_rows


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.round(np.clip(0.5 * y + rng.normal(0.25, 0.3, n), 0, 1), 1)  # many ties
    return y, p


def test_bootstrap_auc_equals_sklearn_on_each_resample():
    y, p = _data()
    rows = resample_rows(len(y), 50, seed=1)
    fast = bootstrap_auc(y, p, rows, chunk=7)
    slow = [roc_auc_score(y[r], p[r]) for r in rows]
    assert np.allclose(fast, slow)


def test_paired_difference_of_identical_runs_is_zero():
    y, p = _data()
    rows = resample_rows(len(y), 200, seed=2)
    assert paired_difference(y, [p], [p], rows) == (0.0, 0.0, 0.0)


def test_paired_difference_is_repeatable_and_contains_the_estimate():
    y, p = _data()
    _, q = _data(seed=3)
    rows = resample_rows(len(y), 500, seed=20261108)
    first = paired_difference(y, [p, q], [q], rows)
    again = paired_difference(y, [p, q], [q], resample_rows(len(y), 500, seed=20261108))
    assert first == again
    assert first[1] <= first[0] <= first[2]


def test_metrics_names_and_ranges():
    y, p = _data()
    m = metrics(y, p, 0.5)
    assert set(m) == {"auc", "f1_macro", "auc_pr"}
    assert all(0 <= v <= 1 for v in m.values())
