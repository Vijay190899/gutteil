"""Paired comparisons of two models on the same test images, with cluster-bootstrap intervals.

Both models score the identical test images (same categories, same official test split), each
under its own seeds. The unit of resampling is the test image, as in ``gutteil.bootstrap``: an
image's outcomes under every seed of model A and every seed of model B are resampled together,
so the interval reflects that the two models are judged on the same parts. Pooled differences
resample within each category (stratified). AUROC differences resample good and defective
images separately so that every replicate has both classes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from gutteil.bootstrap import Interval
from gutteil.metrics import image_auroc

Matrix = npt.NDArray[Any]


def _per_image(outcomes: Matrix) -> npt.NDArray[np.float64]:
    x = np.asarray(outcomes, dtype=np.float64)
    return x.reshape(x.shape[0], -1).mean(axis=1)


def _interval(estimate: float, boot: npt.NDArray[np.float64], n: int, level: float) -> Interval:
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(boot, [tail, 100.0 - tail])
    return Interval(float(estimate), float(lo), float(hi), n, level)


def paired_rate_difference(
    a: Sequence[Matrix],
    b: Sequence[Matrix],
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Pooled (image-weighted) rate of A minus that of B; one (images x seeds) matrix per group.

    ``a[g]`` and ``b[g]`` hold the outcomes (e.g. "rejected") of the same images of group ``g``
    in the same order; the seed counts of A and B may differ.
    """
    if len(a) != len(b) or not a:
        raise ValueError("a and b need the same, non-zero number of groups")
    diffs = []
    for ga, gb in zip(a, b, strict=True):
        if np.shape(ga)[0] != np.shape(gb)[0] or np.shape(ga)[0] == 0:
            raise ValueError("each group needs the same, non-zero number of images in a and b")
        diffs.append(_per_image(ga) - _per_image(gb))
    rng = np.random.default_rng(seed)
    total = sum(d.size for d in diffs)
    sums = np.zeros(n_boot)
    for d in diffs:
        idx = rng.integers(0, d.size, size=(n_boot, d.size))
        sums += d[idx].sum(axis=1)
    estimate = float(np.concatenate(diffs).mean())
    return _interval(estimate, sums / total, total, level)


def auroc_pairs(labels: npt.ArrayLike, scores: npt.ArrayLike) -> float:
    """AUROC as P(defective score > good score) + 0.5 P(tie); equals ``image_auroc``."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("AUROC needs both classes")
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * ties)


@dataclass(frozen=True, slots=True)
class AurocComparison:
    """Seed-averaged AUROC of A and B per group, and their paired differences."""

    a: list[float]
    b: list[float]
    differences: list[Interval]
    mean_difference: Interval


def paired_auroc_difference(
    labels: Sequence[npt.ArrayLike],
    a_scores: Sequence[Matrix],
    b_scores: Sequence[Matrix],
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> AurocComparison:
    """Per-group AUROC difference A - B and the difference of the mean over groups.

    Scores are (images x seeds); AUROC is computed per seed and averaged, as in
    ``gutteil.bootstrap.auroc_bootstrap``. Each replicate resamples defective and good images
    of every group with replacement and applies the same indices to A and B.
    """
    rng = np.random.default_rng(seed)
    per_a, per_b, intervals, boots = [], [], [], []
    for y_raw, sa_raw, sb_raw in zip(labels, a_scores, b_scores, strict=True):
        y = np.asarray(y_raw)
        sa = np.asarray(sa_raw, dtype=np.float64).reshape(y.size, -1)
        sb = np.asarray(sb_raw, dtype=np.float64).reshape(y.size, -1)
        est_a = float(np.mean([image_auroc(y, sa[:, j]) for j in range(sa.shape[1])]))
        est_b = float(np.mean([image_auroc(y, sb[:, j]) for j in range(sb.shape[1])]))
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        boot = np.empty(n_boot)
        for r in range(n_boot):
            p = rng.choice(pos, pos.size)
            n = rng.choice(neg, neg.size)
            auc_a = np.mean([_auc_split(sa[p, j], sa[n, j]) for j in range(sa.shape[1])])
            auc_b = np.mean([_auc_split(sb[p, j], sb[n, j]) for j in range(sb.shape[1])])
            boot[r] = auc_a - auc_b
        per_a.append(est_a)
        per_b.append(est_b)
        intervals.append(_interval(est_a - est_b, boot, int(y.size), level))
        boots.append(boot)
    mean_est = float(np.mean(per_a) - np.mean(per_b))
    n_images = int(sum(np.asarray(y).size for y in labels))
    mean_iv = _interval(mean_est, np.mean(np.stack(boots), axis=0), n_images, level)
    return AurocComparison(per_a, per_b, intervals, mean_iv)


def _auc_split(pos: npt.NDArray[np.float64], neg: npt.NDArray[np.float64]) -> float:
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
