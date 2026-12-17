from __future__ import annotations

import numpy as np
import pytest

from gutteil.bootstrap import auroc_interval, pooled_rate_interval, rate_interval


def test_rate_interval_brackets_estimate_and_averages_seeds() -> None:
    rng = np.random.default_rng(0)
    outcomes = rng.random((200, 3)) < 0.1
    iv = rate_interval(outcomes, n_boot=500, seed=1)
    assert iv.low <= iv.estimate <= iv.high
    assert iv.estimate == pytest.approx(outcomes.mean())
    assert iv.n == 200
    assert iv.to_dict()["ci_low"] == iv.low
    one_d = rate_interval(outcomes[:, 0], n_boot=100)
    assert one_d.estimate == pytest.approx(outcomes[:, 0].mean())
    with pytest.raises(ValueError, match="no observations"):
        rate_interval(np.zeros((0, 3), dtype=bool))


def test_cluster_bootstrap_is_wider_than_naive_when_seeds_agree() -> None:
    """Identical outcomes across seeds carry no extra information; resampling images keeps
    the interval honest instead of shrinking it by sqrt(seeds)."""
    rng = np.random.default_rng(2)
    per_image = rng.random(100) < 0.2
    outcomes = np.repeat(per_image[:, None], 5, axis=1)
    cluster = rate_interval(outcomes, n_boot=2000, seed=0)
    naive = rate_interval(outcomes.reshape(-1), n_boot=2000, seed=0)
    assert (cluster.high - cluster.low) > 1.8 * (naive.high - naive.low)


def test_pooled_micro_and_macro() -> None:
    a = np.zeros((100, 2), dtype=bool)
    b = np.ones((10, 2), dtype=bool)
    micro = pooled_rate_interval([a, b], n_boot=200, weighting="micro")
    macro = pooled_rate_interval([a, b], n_boot=200, weighting="macro")
    assert micro.estimate == pytest.approx(10 / 110)
    assert macro.estimate == pytest.approx(0.5)
    assert micro.n == 110
    with pytest.raises(ValueError, match="weighting"):
        pooled_rate_interval([a], weighting="median")
    with pytest.raises(ValueError, match="observations"):
        pooled_rate_interval([np.zeros((0, 2), dtype=bool)])


def test_auroc_interval() -> None:
    rng = np.random.default_rng(0)
    labels = np.array([0] * 50 + [1] * 50)
    scores = np.stack([labels + rng.normal(0, 0.8, 100) for _ in range(3)], axis=1)
    iv = auroc_interval(labels, scores, n_boot=200)
    assert 0.7 < iv.estimate < 1.0
    assert iv.low <= iv.estimate <= iv.high
    flat = auroc_interval(labels, scores[:, 0], n_boot=50)
    assert flat.n == 100
    with pytest.raises(ValueError, match="both classes"):
        auroc_interval(np.zeros(10), np.zeros(10))
