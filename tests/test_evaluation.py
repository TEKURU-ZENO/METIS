import numpy as np

from metis.evaluation import holm, ratio_ci


def test_interval_covers_true_ratio():
    rng, hits = np.random.default_rng(0), 0
    for i in range(200):
        level = rng.gamma(5, 40, 30)
        r = ratio_ci(rng.poisson(0.8 * level), rng.poisson(level), resamples=1000, seed=i)
        hits += r[1] <= 0.8 <= r[2]
    assert 0.88 <= hits / 200 <= 0.99


def test_zero_failures_do_not_crash():
    assert np.isnan(ratio_ci([0, 0], [0, 0])[0])
    assert ratio_ci([0, 0], [3, 0])[0] == 0
    assert ratio_ci([5, 5], [5, 5])[3] == 1.0


def test_holm():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
