"""Cluster bootstrap confidence intervals for decision rates.

The unit of resampling is the *test image*. Every test image is scored once per seed (each
seed has its own fit/calibration split and therefore its own memory bank and threshold), so
the seed-level outcomes of one image are dependent. Resampling whole images and averaging
over seeds inside each replicate keeps that dependence intact (a cluster bootstrap), instead
of pretending to have ``n_images x n_seeds`` independent observations.

Pooled intervals resample within each category (stratified), so every replicate keeps the
category sizes of the real test set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from gutteil.metrics import image_auroc

BoolMatrix = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class Interval:
    """Point estimate with a percentile bootstrap interval."""

    estimate: float
    low: float
    high: float
    n: int  # number of resampled units (images)
    level: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form."""
        return {
            "estimate": self.estimate,
            "ci_low": self.low,
            "ci_high": self.high,
            "n": self.n,
            "level": self.level,
        }


def _percentiles(samples: npt.NDArray[np.float64], level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(samples, [tail, 100.0 - tail])
    return float(lo), float(hi)


def rate_interval(
    outcomes: BoolMatrix, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> Interval:
    """Interval for the mean of an (images x seeds) boolean outcome matrix."""
    x = np.asarray(outcomes, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    if n == 0:
        raise ValueError("no observations")
    per_image = x.mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = per_image[idx].mean(axis=1)
    lo, hi = _percentiles(boot, level)
    return Interval(float(per_image.mean()), lo, hi, n, level)


def pooled_rate_interval(
    groups: Sequence[BoolMatrix],
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    weighting: str = "micro",
) -> Interval:
    """Interval for a rate pooled over categories, resampling images within each category.

    ``micro`` weights every image equally (the share of all good parts rejected); ``macro``
    weights every category equally (the mean of per-category rates).
    """
    if weighting not in ("micro", "macro"):
        raise ValueError("weighting must be 'micro' or 'macro'")
    arrays = [np.asarray(g, dtype=np.float64) for g in groups]
    if not arrays or any(a.shape[0] == 0 for a in arrays):
        raise ValueError("every group needs observations")
    per_image = [a.reshape(a.shape[0], -1).mean(axis=1) for a in arrays]
    rng = np.random.default_rng(seed)
    sums = np.zeros(n_boot)
    means = np.zeros((n_boot, len(per_image)))
    for j, p in enumerate(per_image):
        idx = rng.integers(0, p.size, size=(n_boot, p.size))
        draws = p[idx]
        sums += draws.sum(axis=1)
        means[:, j] = draws.mean(axis=1)
    total = sum(p.size for p in per_image)
    if weighting == "micro":
        boot = sums / total
        estimate = float(np.concatenate(per_image).mean())
    else:
        boot = means.mean(axis=1)
        estimate = float(np.mean([p.mean() for p in per_image]))
    lo, hi = _percentiles(boot, level)
    return Interval(estimate, lo, hi, total, level)


def auroc_bootstrap(
    labels: npt.ArrayLike,
    scores: npt.ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, npt.NDArray[np.float64]]:
    """Seed-averaged image AUROC and its bootstrap replicates; ``scores`` is (images x seeds).

    Resampling is stratified by label so every replicate has both classes, and whole images
    are resampled so an image's scores under different seeds stay together.
    """
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim == 1:
        s = s[:, None]
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("AUROC needs both classes")
    estimate = float(np.mean([image_auroc(y, s[:, j]) for j in range(s.shape[1])]))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        boot[b] = np.mean([image_auroc(y[idx], s[idx, j]) for j in range(s.shape[1])])
    return estimate, boot


def auroc_interval(
    labels: npt.ArrayLike,
    scores: npt.ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Percentile interval for the seed-averaged image AUROC."""
    estimate, boot = auroc_bootstrap(labels, scores, n_boot=n_boot, seed=seed)
    lo, hi = _percentiles(boot, level)
    return Interval(estimate, lo, hi, int(np.asarray(labels).size), level)
