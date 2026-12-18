"""Per-category certification gate for the false-reject guarantee.

A category (product variant) is *certified* at a budget alpha when the system can stand behind
"at most alpha of good parts are rejected". Two things must hold:

1. **Feasibility.** The calibration set is large enough for the method: split conformal needs
   n >= ceil(1/alpha) - 1 (99 at 1 %), the calibration-conditional (PAC) threshold needs
   (1 - alpha)^n <= delta (230 at 1 %, delta = 10 %).
2. **Exchangeability is not contradicted.** For every seed, the number of good test parts above
   the threshold must be plausible under the exact Beta-Binomial law that holds when good test
   scores are exchangeable with the calibration scores (p >= ``p_floor``, default 0.01).

The gate is deliberately conservative and explicit: a category that fails it is reported as
"not certified" with the reason, which is the signal a station's drift monitor raises in
production (ADR-0015). The measured false-reject and escape rates are reported either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from gutteil.calibration import (
    ConformalThreshold,
    min_calibration_size,
    min_pac_calibration_size,
    pac_threshold,
    split_conformal_threshold,
)
from gutteil.errors import InsufficientCalibrationError

Method = Literal["marginal", "pac"]
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SeedCheck:
    """One seed's threshold and the exchangeability tail test at that threshold."""

    seed: int
    n_cal: int
    rank: int
    threshold: float
    good_rejected: int
    n_good: int
    tail_p: float


@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Whether one category is certified at one budget with one method, and why."""

    category: str
    alpha: float
    method: Method
    delta: float | None
    certified: bool
    reason: str
    seeds: tuple[SeedCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form."""
        out = asdict(self)
        out["seeds"] = [asdict(s) for s in self.seeds]
        return out


def tail_p_value(good_rejected: int, n_good: int, n_cal: int, rank: int) -> float:
    """P(X >= observed) for X ~ Beta-Binomial(n_good, n_cal - rank + 1, rank).

    Exact under exchangeability of good test and calibration scores (continuous scores).
    """
    if good_rejected <= 0:
        return 1.0
    return float(stats.betabinom.sf(good_rejected - 1, n_good, n_cal - rank + 1, rank))


def min_flagged(n_good: int, n_cal: int, rank: int, p_floor: float = 0.01) -> int | None:
    """Fewest good test parts above the threshold that the tail test flags (p < ``p_floor``)."""
    for x in range(1, n_good + 1):
        if tail_p_value(x, n_good, n_cal, rank) < p_floor:
            return x
    return None


def flag_probability(
    true_frr: float, n_good: int, n_cal: int, rank: int, p_floor: float = 0.01
) -> float:
    """Chance that one seed is flagged if good parts are rejected at ``true_frr``.

    Treats the number of rejected good test parts as Binomial(n_good, true_frr): the power of
    the gate against a category whose real false-reject rate is ``true_frr``.
    """
    x = min_flagged(n_good, n_cal, rank, p_floor)
    if x is None:
        return 0.0
    return float(stats.binom.sf(x - 1, n_good, true_frr))


def _threshold(cal: FloatArray, alpha: float, method: Method, delta: float) -> ConformalThreshold:
    if method == "marginal":
        return split_conformal_threshold(cal, alpha)
    return pac_threshold(cal, alpha, delta)


def gate_category(
    category: str,
    cal_scores: Sequence[FloatArray],
    good_test_scores: Sequence[FloatArray],
    seeds: Sequence[int],
    alpha: float,
    method: Method = "marginal",
    delta: float = 0.1,
    p_floor: float = 0.01,
) -> GateVerdict:
    """Certify one category at one budget from per-seed calibration and good test scores."""
    if not (len(cal_scores) == len(good_test_scores) == len(seeds)):
        raise ValueError("one calibration and one test score array per seed")
    checks: list[SeedCheck] = []
    d = delta if method == "pac" else None
    for seed, cal_raw, good_raw in zip(seeds, cal_scores, good_test_scores, strict=True):
        cal = np.asarray(cal_raw, dtype=np.float64)
        good = np.asarray(good_raw, dtype=np.float64)
        try:
            th = _threshold(cal, alpha, method, delta)
        except InsufficientCalibrationError:
            need = (
                min_calibration_size(alpha)
                if method == "marginal"
                else min_pac_calibration_size(alpha, delta)
            )
            return GateVerdict(
                category,
                alpha,
                method,
                d,
                False,
                f"not certifiable: needs at least {need} calibration images, has {cal.size}",
                tuple(checks),
            )
        rejected = int((good > th.threshold).sum())
        checks.append(
            SeedCheck(
                seed=seed,
                n_cal=cal.size,
                rank=th.rank,
                threshold=th.threshold,
                good_rejected=rejected,
                n_good=good.size,
                tail_p=tail_p_value(rejected, good.size, cal.size, th.rank),
            )
        )
    worst = min(checks, key=lambda c: c.tail_p)
    if worst.tail_p < p_floor:
        reason = (
            f"not certified: good test parts score higher than calibration parts "
            f"({worst.good_rejected} of {worst.n_good} rejected on seed {worst.seed}, "
            f"exact tail test p = {worst.tail_p:.2g})"
        )
        return GateVerdict(category, alpha, method, d, False, reason, tuple(checks))
    return GateVerdict(
        category,
        alpha,
        method,
        d,
        True,
        f"certified: no seed contradicts exchangeability (smallest p = {worst.tail_p:.2g})",
        tuple(checks),
    )
