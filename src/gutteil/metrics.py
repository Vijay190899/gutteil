"""Evaluation metrics: decision rates, image AUROC, pixel AUROC/AP and AU-PRO.

Decision rates are the headline (docs/EVAL_PROTOCOL.md):

* false-reject rate (FRR): share of good parts with score > threshold (scrapped good parts);
* escape rate: share of defective parts with score <= threshold (defects shipped; in German
  quality practice, *Schlupf*).

AU-PRO follows Bergmann et al. (MVTec AD, IJCV 2021): the per-region overlap (PRO) curve
gives every connected defect region equal weight, its false-positive rate is computed over
all defect-free pixels of all test images (good images included), and the area under the
curve up to FPR = 0.3 is divided by 0.3 so a perfect map scores 1.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

FloatArray = npt.NDArray[np.floating[Any]]
BoolArray = npt.NDArray[np.bool_]

_EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


def false_reject_rate(good_scores: npt.ArrayLike, threshold: float) -> float:
    """Fraction of good parts rejected (score strictly above the threshold)."""
    s = np.asarray(good_scores, dtype=np.float64)
    if s.size == 0:
        raise ValueError("no good-part scores")
    return float(np.mean(s > threshold))


def escape_rate(defect_scores: npt.ArrayLike, threshold: float) -> float:
    """Fraction of defective parts accepted (score at or below the threshold)."""
    s = np.asarray(defect_scores, dtype=np.float64)
    if s.size == 0:
        raise ValueError("no defective-part scores")
    return float(np.mean(s <= threshold))


def image_auroc(labels: npt.ArrayLike, scores: npt.ArrayLike) -> float:
    """Area under the ROC curve of image scores (label 1 = defective)."""
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def pixel_auroc(masks: BoolArray, maps: FloatArray) -> float:
    """Pixel-level AUROC over all test pixels, good images included."""
    return float(roc_auc_score(masks.ravel(), maps.ravel()))


def pixel_average_precision(masks: BoolArray, maps: FloatArray) -> float:
    """Pixel-level average precision (area under the precision-recall curve)."""
    return float(average_precision_score(masks.ravel(), maps.ravel()))


def pro_curve(masks: BoolArray, maps: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Exact PRO curve: false-positive rate and mean per-region overlap at every threshold.

    Each threshold is one of the score values; a pixel counts as positive when its score is
    at or above the threshold. Returned arrays start at (0, 0) and are non-decreasing.
    """
    if masks.shape != maps.shape or masks.ndim != 3:
        raise ValueError(f"masks {masks.shape} and maps {maps.shape} must both be (N, H, W)")
    region_ids = np.zeros(masks.shape, dtype=np.int64)
    n_regions = 0
    for i in range(masks.shape[0]):
        labelled, count = ndimage.label(masks[i], structure=_EIGHT_CONNECTED)
        if count:
            region_ids[i] = np.where(labelled > 0, labelled + n_regions, 0)
            n_regions += count
    if n_regions == 0:
        raise ValueError("PRO needs at least one defect region")
    ok = ~masks
    n_ok = int(ok.sum())
    if n_ok == 0:
        raise ValueError("PRO needs at least one defect-free pixel")

    flat_ids = region_ids.ravel()
    region_sizes = np.bincount(flat_ids, minlength=n_regions + 1).astype(np.float64)
    fpr_w = ok.ravel().astype(np.float64) / n_ok
    pro_w = np.zeros(flat_ids.size, dtype=np.float64)
    in_region = flat_ids > 0
    pro_w[in_region] = 1.0 / (region_sizes[flat_ids[in_region]] * n_regions)

    scores = maps.ravel()
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    fpr = np.cumsum(fpr_w[order])
    pro = np.cumsum(pro_w[order])
    # With ties, only the last pixel of a run of equal scores marks a valid threshold.
    keep = np.append(np.diff(sorted_scores) != 0, True)
    fpr = np.concatenate([[0.0], fpr[keep]])
    pro = np.concatenate([[0.0], pro[keep]])
    return np.clip(fpr, 0.0, 1.0), np.clip(pro, 0.0, 1.0)


def area_up_to(x: FloatArray, y: FloatArray, x_max: float) -> float:
    """Trapezoidal area under y(x) for x in [0, x_max], interpolating y at ``x_max``."""
    if x_max <= 0:
        raise ValueError("x_max must be positive")
    inside = x <= x_max
    xs = x[inside]
    ys = y[inside]
    if xs[-1] < x_max and np.any(~inside):
        j = int(np.argmax(~inside))  # first point beyond x_max
        x0, x1, y0, y1 = x[j - 1], x[j], y[j - 1], y[j]
        y_at = y0 + (y1 - y0) * (x_max - x0) / (x1 - x0) if x1 > x0 else y1
        xs = np.append(xs, x_max)
        ys = np.append(ys, y_at)
    return float(np.trapezoid(ys, xs))


def au_pro(masks: BoolArray, maps: FloatArray, fpr_limit: float = 0.3) -> float:
    """Normalised area under the PRO curve up to ``fpr_limit`` (1.0 is perfect)."""
    fpr, pro = pro_curve(masks, maps)
    return area_up_to(fpr, pro, fpr_limit) / fpr_limit


def pro_curve_binned(
    pairs: Iterable[tuple[BoolArray, FloatArray]], lo: float, hi: float, bins: int = 4000
) -> tuple[FloatArray, FloatArray]:
    """PRO curve from score histograms, streaming one image at a time.

    Same definition as ``pro_curve`` (8-connected regions weighted equally, FPR over all
    defect-free pixels), but thresholds are the ``bins`` + 1 edges of a fixed grid on
    [lo, hi]. Memory does not grow with image size, so maps can be scored at the dataset's
    native resolution. Scores outside [lo, hi] are clipped into the end bins.
    """
    edges = np.linspace(lo, hi, bins + 1)
    ok_hist = np.zeros(bins, dtype=np.int64)
    region_counts: list[npt.NDArray[np.int64]] = []
    for mask, amap in pairs:
        if mask.shape != amap.shape:
            raise ValueError(f"mask {mask.shape} and map {amap.shape} differ")
        idx = np.clip(np.searchsorted(edges, amap.ravel(), side="right") - 1, 0, bins - 1)
        flat_mask = mask.ravel()
        ok_hist += np.bincount(idx[~flat_mask], minlength=bins)
        labelled, count = ndimage.label(mask, structure=_EIGHT_CONNECTED)
        if count:
            lab = labelled.ravel()[flat_mask]
            joint = np.bincount(lab * bins + idx[flat_mask], minlength=(count + 1) * bins)
            region_counts.extend(joint.reshape(count + 1, bins)[1:])
    if not region_counts:
        raise ValueError("PRO needs at least one defect region")
    n_ok = int(ok_hist.sum())
    if n_ok == 0:
        raise ValueError("PRO needs at least one defect-free pixel")
    # Fraction of pixels at or above each bin's lower edge, from the top bin downwards.
    fpr = np.cumsum(ok_hist[::-1]) / n_ok
    regions = np.stack(region_counts).astype(np.float64)
    overlap = np.cumsum(regions[:, ::-1], axis=1) / regions.sum(axis=1, keepdims=True)
    pro = overlap.mean(axis=0)
    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], pro])


def au_pro_binned(
    pairs: Iterable[tuple[BoolArray, FloatArray]],
    lo: float,
    hi: float,
    bins: int = 4000,
    fpr_limit: float = 0.3,
) -> float:
    """Normalised area under the binned PRO curve up to ``fpr_limit``."""
    fpr, pro = pro_curve_binned(pairs, lo, hi, bins)
    return area_up_to(fpr, pro, fpr_limit) / fpr_limit
