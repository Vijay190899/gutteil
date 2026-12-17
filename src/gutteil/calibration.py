"""Split-conformal reject thresholds with a finite-sample false-reject guarantee.

Setting. A station rejects a part when its anomaly score exceeds a threshold ``tau``. The
plant fixes a false-reject budget ``alpha``: the share of good parts it is willing to scrap.
We hold out ``n`` good images that the model never saw (the calibration set), score them, and
set ``tau`` from their order statistics.

Marginal guarantee (``split_conformal_threshold``). Let ``s_(1) <= ... <= s_(n)`` be the
sorted calibration scores and ``k = ceil((n + 1)(1 - alpha))``. If ``k <= n`` set
``tau = s_(k)``. If the calibration scores and the score of a new good part are exchangeable,

    P(score_new > tau) <= alpha,

where the probability is over both the calibration draw and the new part. With continuous
scores (no ties) it is also at least ``alpha - 1 / (n + 1)``. The guarantee needs
``k <= n``, i.e. ``n >= ceil(1 / alpha) - 1`` (99 images for alpha = 1 %, 19 for 5 %).

Calibration-conditional guarantee (``pac_threshold``). The marginal statement averages over
calibration draws; a single deployed threshold can be unlucky. For a fixed calibration set the
false-reject rate of ``tau = s_(k)`` is ``1 - F(s_(k))``, which is Beta(n - k + 1, k)
distributed for continuous scores. Choosing the smallest ``k`` with
``P(Binomial(n, 1 - alpha) >= k) <= delta`` gives

    P_calibration( FRR(tau) > alpha ) <= delta,

i.e. the deployed threshold keeps the false-reject rate at or below ``alpha`` with
confidence ``1 - delta``. This costs more calibration images (230 for alpha = 1 %,
delta = 10 %).

Neither guarantee covers drift: once good parts look different from the calibration images
(new lamp, new supplier), exchangeability fails and the threshold must be recalibrated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from gutteil.errors import InsufficientCalibrationError

Guarantee = Literal["marginal", "pac"]

FloatArray = npt.NDArray[np.floating[Any]]


@dataclass(frozen=True, slots=True)
class ConformalThreshold:
    """A reject threshold together with the statement it certifies."""

    alpha: float
    n_calibration: int
    rank: int  # 1-based order statistic used as the threshold
    threshold: float
    guarantee: Guarantee
    delta: float | None = None  # only for the calibration-conditional guarantee

    @property
    def expected_frr_upper(self) -> float:
        """Upper bound on the expected false-reject rate, (n - k + 1) / (n + 1).

        For tie-free (continuous) scores this is the exact expectation; ties can only lower it.
        It is at most alpha by the choice of k, and at least alpha - 1/(n + 1).
        """
        return (self.n_calibration - self.rank + 1) / (self.n_calibration + 1)

    def statement(self) -> str:
        """Human-readable version of what this threshold guarantees."""
        if self.guarantee == "marginal":
            return (
                f"P(good part rejected) <= {self.alpha:g} over calibration draws and parts, "
                f"given exchangeable good-part scores (n={self.n_calibration}, "
                f"rank {self.rank})"
            )
        return (
            f"P(FRR > {self.alpha:g}) <= {self.delta:g} over calibration draws, given "
            f"exchangeable good-part scores (n={self.n_calibration}, rank {self.rank})"
        )

    def reject(self, scores: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """Reject rule: a part is rejected when its score is strictly above the threshold."""
        return np.asarray(scores, dtype=np.float64) > self.threshold

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form including the derived bounds and the statement."""
        out = asdict(self)
        out["expected_frr_upper"] = self.expected_frr_upper
        out["statement"] = self.statement()
        return out


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def alpha_tag(alpha: float) -> str:
    """Stable key for a budget, e.g. 0.01 -> 'a01', 0.05 -> 'a05'.

    Only whole percentages are allowed so that two budgets can never share a key.
    """
    _check_alpha(alpha)
    pct = alpha * 100
    if abs(pct - round(pct)) > 1e-9:
        raise ValueError(f"alpha must be a whole percentage for result keys, got {alpha}")
    return f"a{round(pct):02d}"


def min_calibration_size(alpha: float) -> int:
    """Smallest n for which the marginal guarantee at level ``alpha`` is attainable."""
    _check_alpha(alpha)
    # k = ceil((n + 1)(1 - alpha)) <= n  <=>  n >= (1 - alpha) / alpha, up to float rounding.
    n = max(1, math.ceil((1.0 - alpha) / alpha - 1e-9))
    while conformal_rank(n, alpha) > n:
        n += 1
    return n


def conformal_rank(n: int, alpha: float) -> int:
    """The order statistic k = ceil((n + 1)(1 - alpha)) used by split conformal."""
    _check_alpha(alpha)
    if n < 1:
        raise ValueError("n must be positive")
    # Guard against float error such as (99 + 1) * 0.99 = 98.99999999999999.
    return math.ceil((n + 1) * (1.0 - alpha) - 1e-9)


def pac_rank(n: int, alpha: float, delta: float) -> int | None:
    """Smallest k with P(Binomial(n, 1 - alpha) >= k) <= delta, or ``None`` if none exists."""
    _check_alpha(alpha)
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    ks = np.arange(1, n + 1)
    tail = stats.binom.sf(ks - 1, n, 1.0 - alpha)  # P(X >= k)
    ok = np.nonzero(tail <= delta)[0]
    return int(ks[ok[0]]) if ok.size else None


def _sorted_scores(scores: Sequence[float] | FloatArray) -> FloatArray:
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        raise InsufficientCalibrationError("no calibration scores")
    if not np.all(np.isfinite(arr)):
        raise ValueError("calibration scores must be finite")
    return np.sort(arr)


def split_conformal_threshold(
    scores: Sequence[float] | FloatArray, alpha: float
) -> ConformalThreshold:
    """Threshold with E[false-reject rate] <= alpha (marginal split-conformal guarantee)."""
    s = _sorted_scores(scores)
    n = s.size
    k = conformal_rank(n, alpha)
    if k > n:
        raise InsufficientCalibrationError(
            f"alpha={alpha:g} needs at least {min_calibration_size(alpha)} calibration "
            f"images, got {n}"
        )
    return ConformalThreshold(alpha, n, k, float(s[k - 1]), "marginal")


def pac_threshold(
    scores: Sequence[float] | FloatArray, alpha: float, delta: float
) -> ConformalThreshold:
    """Threshold with P(false-reject rate > alpha) <= delta over the calibration draw."""
    s = _sorted_scores(scores)
    n = s.size
    k = pac_rank(n, alpha, delta)
    if k is None:
        raise InsufficientCalibrationError(
            f"alpha={alpha:g}, delta={delta:g} is not attainable with {n} calibration images"
        )
    return ConformalThreshold(alpha, n, k, float(s[k - 1]), "pac", delta)


def min_pac_calibration_size(alpha: float, delta: float) -> int:
    """Smallest n for which ``pac_threshold`` exists: (1 - alpha)^n <= delta."""
    _check_alpha(alpha)
    return math.ceil(math.log(delta) / math.log(1.0 - alpha))
