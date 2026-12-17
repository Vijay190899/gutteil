from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from gutteil.calibration import (
    alpha_tag,
    conformal_rank,
    min_calibration_size,
    min_pac_calibration_size,
    pac_rank,
    pac_threshold,
    split_conformal_threshold,
)
from gutteil.errors import InsufficientCalibrationError


@pytest.mark.parametrize(
    ("n", "alpha", "expected"),
    [(100, 0.01, 100), (180, 0.01, 180), (180, 0.05, 172), (19, 0.05, 19), (99, 0.01, 99)],
)
def test_conformal_rank(n: int, alpha: float, expected: int) -> None:
    assert conformal_rank(n, alpha) == expected
    assert conformal_rank(n, alpha) == math.ceil((n + 1) * (1 - alpha) - 1e-9)


def test_min_calibration_size_matches_rank_rule() -> None:
    for alpha in (0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
        n = min_calibration_size(alpha)
        assert conformal_rank(n, alpha) <= n
        assert n == 1 or conformal_rank(n - 1, alpha) > n - 1
    assert min_calibration_size(0.01) == 99
    assert min_calibration_size(0.05) == 19


def test_threshold_is_the_kth_order_statistic() -> None:
    scores = np.arange(1, 101, dtype=float)[::-1]  # unsorted input
    th = split_conformal_threshold(scores, 0.05)
    assert th.rank == 96
    assert th.threshold == 96.0
    assert th.n_calibration == 100
    assert th.guarantee == "marginal"
    assert th.expected_frr_upper == pytest.approx(5 / 101)
    assert "n=100" in th.statement()
    d = th.to_dict()
    assert d["threshold"] == 96.0
    assert "statement" in d


def test_reject_rule_is_strictly_above_threshold() -> None:
    th = split_conformal_threshold(np.arange(100.0), 0.05)
    assert th.reject([th.threshold]).tolist() == [False]
    assert th.reject([th.threshold + 1e-9]).tolist() == [True]


def test_too_few_calibration_images_raises() -> None:
    with pytest.raises(InsufficientCalibrationError, match="at least 99"):
        split_conformal_threshold(np.random.default_rng(0).random(90), 0.01)
    with pytest.raises(InsufficientCalibrationError):
        split_conformal_threshold([], 0.1)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_alpha_must_be_a_probability(bad: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        split_conformal_threshold(np.arange(10.0), bad)


def test_non_finite_scores_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        split_conformal_threshold([1.0, float("nan")] * 50, 0.1)


def test_rank_needs_positive_n() -> None:
    with pytest.raises(ValueError, match="positive"):
        conformal_rank(0, 0.1)


def test_pac_rank_against_binomial_tail() -> None:
    n, alpha, delta = 300, 0.05, 0.1
    k = pac_rank(n, alpha, delta)
    assert k is not None
    assert stats.binom.sf(k - 1, n, 1 - alpha) <= delta
    assert stats.binom.sf(k - 2, n, 1 - alpha) > delta
    assert k >= conformal_rank(n, alpha)  # stricter than the marginal rank


def test_pac_threshold_and_min_size() -> None:
    assert min_pac_calibration_size(0.01, 0.1) == 230
    assert pac_rank(229, 0.01, 0.1) is None
    th = pac_threshold(np.arange(230.0), 0.01, 0.1)
    assert th.guarantee == "pac"
    assert th.delta == 0.1
    assert "P(FRR > 0.01) <= 0.1" in th.statement()
    with pytest.raises(InsufficientCalibrationError):
        pac_threshold(np.arange(100.0), 0.01, 0.1)
    with pytest.raises(ValueError, match="delta"):
        pac_rank(100, 0.05, 1.5)


# --- Simulation: the guarantee holds across many synthetic calibration draws --------------


def _true_frr(thresholds: np.ndarray, dist: stats.rv_continuous) -> np.ndarray:
    return dist.sf(thresholds)


@pytest.mark.parametrize("dist", [stats.expon(), stats.lognorm(s=1.0), stats.norm(5, 2)])
@pytest.mark.parametrize(("n", "alpha"), [(100, 0.01), (180, 0.01), (100, 0.05), (50, 0.1)])
def test_marginal_guarantee_holds_in_simulation(
    dist: stats.rv_continuous, n: int, alpha: float
) -> None:
    """E[FRR] over 20,000 calibration draws lies in [alpha - 1/(n+1), alpha] (Monte Carlo)."""
    rng = np.random.default_rng(1234)
    draws = 20_000
    cal = np.sort(dist.rvs(size=(draws, n), random_state=rng), axis=1)
    k = conformal_rank(n, alpha)
    frr = _true_frr(cal[:, k - 1], dist)
    mean = frr.mean()
    se = frr.std(ddof=1) / math.sqrt(draws)
    exact = (n - k + 1) / (n + 1)  # E[Beta(n - k + 1, k)]
    assert exact <= alpha + 1e-12
    assert exact >= alpha - 1 / (n + 1)
    assert abs(mean - exact) < 4 * se
    assert mean <= alpha + 4 * se


@pytest.mark.parametrize(("n", "alpha", "delta"), [(300, 0.05, 0.1), (500, 0.01, 0.1)])
def test_pac_guarantee_holds_in_simulation(n: int, alpha: float, delta: float) -> None:
    """P(FRR > alpha) over 20,000 calibration draws stays at or below delta."""
    rng = np.random.default_rng(99)
    draws = 20_000
    dist = stats.gamma(a=2.0)
    cal = np.sort(dist.rvs(size=(draws, n), random_state=rng), axis=1)
    k = pac_rank(n, alpha, delta)
    assert k is not None
    frr = dist.sf(cal[:, k - 1])
    violation = float(np.mean(frr > alpha))
    se = math.sqrt(delta * (1 - delta) / draws)
    assert violation <= delta + 4 * se


def test_end_to_end_empirical_frr_on_fresh_parts() -> None:
    """Simulate the station: calibrate, then judge fresh good parts, many times over."""
    rng = np.random.default_rng(7)
    alpha, n, fresh, reps = 0.05, 120, 400, 2000
    rates = np.empty(reps)
    for r in range(reps):
        cal = rng.gamma(3.0, size=n)
        th = split_conformal_threshold(cal, alpha)
        rates[r] = th.reject(rng.gamma(3.0, size=fresh)).mean()
    assert rates.mean() <= alpha + 4 * rates.std(ddof=1) / math.sqrt(reps)
    assert rates.mean() >= alpha - 1 / (n + 1) - 0.005


def test_alpha_tags_are_unique_whole_percentages() -> None:
    assert alpha_tag(0.01) == "a01"
    assert alpha_tag(0.05) == "a05"
    assert alpha_tag(0.1) == "a10"
    with pytest.raises(ValueError, match="whole percentage"):
        alpha_tag(0.005)
    with pytest.raises(ValueError, match="whole percentage"):
        alpha_tag(0.025)
