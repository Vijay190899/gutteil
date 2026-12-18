from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from gutteil import metrics


def test_decision_rates() -> None:
    assert metrics.false_reject_rate([0.1, 0.5, 0.9, 1.0], 0.5) == 0.5
    assert metrics.escape_rate([0.4, 0.5, 0.6, 2.0], 0.5) == 0.5
    with pytest.raises(ValueError, match="good"):
        metrics.false_reject_rate([], 0.5)
    with pytest.raises(ValueError, match="defective"):
        metrics.escape_rate([], 0.5)


def test_image_auroc() -> None:
    assert metrics.image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.image_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def _brute_force_pro(masks: np.ndarray, maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct definition: for each threshold, FPR over ok pixels and mean overlap per region."""
    regions = []
    for i in range(masks.shape[0]):
        lab, n = ndimage.label(masks[i], structure=np.ones((3, 3)))
        regions += [(i, lab == r) for r in range(1, n + 1)]
    ok = ~masks
    fprs, pros = [0.0], [0.0]
    for t in np.unique(maps)[::-1]:
        pred = maps >= t
        fprs.append((pred & ok).sum() / ok.sum())
        pros.append(np.mean([(pred[i] & reg).sum() / reg.sum() for i, reg in regions]))
    return np.array(fprs), np.array(pros)


def _random_case(seed: int, ties: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    masks = np.zeros((4, 12, 12), dtype=bool)
    masks[0, 2:5, 2:6] = True
    masks[0, 8:11, 8:10] = True  # second region in the same image
    masks[1, 0:3, 9:12] = True
    # images 2 and 3 are good parts: their pixels only count toward the FPR
    maps = rng.random(masks.shape) + masks * rng.random(masks.shape) * 0.8
    if ties:
        maps = np.round(maps, 1)
    return masks, maps


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pro_curve_matches_brute_force(seed: int, ties: bool) -> None:
    masks, maps = _random_case(seed, ties)
    fpr, pro = metrics.pro_curve(masks, maps)
    bf_fpr, bf_pro = _brute_force_pro(masks, maps)
    np.testing.assert_allclose(fpr, bf_fpr, atol=1e-12)
    np.testing.assert_allclose(pro, bf_pro, atol=1e-12)


@pytest.mark.parametrize("limit", [0.05, 0.3, 1.0])
def test_au_pro_matches_brute_force_integral(limit: float) -> None:
    masks, maps = _random_case(5)
    bf_fpr, bf_pro = _brute_force_pro(masks, maps)
    expected = metrics.area_up_to(bf_fpr, bf_pro, limit) / limit
    assert metrics.au_pro(masks, maps, limit) == pytest.approx(expected, abs=1e-12)


def test_au_pro_perfect_and_inverted_maps() -> None:
    masks, _ = _random_case(0)
    perfect = masks.astype(float)
    assert metrics.au_pro(masks, perfect) == pytest.approx(1.0)
    inverted = 1.0 - perfect
    assert metrics.au_pro(masks, inverted) == pytest.approx(0.0)


def test_au_pro_random_map_is_about_fpr_limit_over_two() -> None:
    """For a map that ignores defects, PRO ~= FPR, so AU-PRO(0.3) ~= 0.15."""
    rng = np.random.default_rng(3)
    masks = np.zeros((20, 32, 32), dtype=bool)
    for i in range(10):
        masks[i, 5:15, 5:15] = True
    assert metrics.au_pro(masks, rng.random(masks.shape)) == pytest.approx(0.15, abs=0.02)


def test_area_up_to_interpolates_at_limit() -> None:
    x = np.array([0.0, 0.2, 0.4, 1.0])
    y = np.array([0.0, 0.5, 1.0, 1.0])
    # area to 0.3: 0.5*0.2*0.5 + (0.5 + 0.75)/2*0.1 = 0.05 + 0.0625
    assert metrics.area_up_to(x, y, 0.3) == pytest.approx(0.1125)
    assert metrics.area_up_to(x, y, 0.4) == pytest.approx(0.05 + 0.15)
    with pytest.raises(ValueError, match="positive"):
        metrics.area_up_to(x, y, 0.0)


def test_pro_curve_input_errors() -> None:
    masks = np.zeros((2, 4, 4), dtype=bool)
    with pytest.raises(ValueError, match="defect region"):
        metrics.pro_curve(masks, np.zeros((2, 4, 4)))
    with pytest.raises(ValueError, match="must both be"):
        metrics.pro_curve(masks, np.zeros((2, 4, 5)))
    with pytest.raises(ValueError, match="defect-free"):
        metrics.pro_curve(np.ones((1, 2, 2), dtype=bool), np.zeros((1, 2, 2)))


def test_pixel_metrics() -> None:
    masks, maps = _random_case(1)
    auc = metrics.pixel_auroc(masks, maps)
    ap = metrics.pixel_average_precision(masks, maps)
    assert 0.5 < auc <= 1.0
    assert masks.mean() < ap <= 1.0
    assert metrics.pixel_auroc(masks, masks.astype(float)) == 1.0


@pytest.mark.parametrize("seed", [0, 1])
def test_binned_au_pro_matches_exact(seed: int) -> None:
    masks, maps = _random_case(seed)
    exact = metrics.au_pro(masks, maps)
    pairs = list(zip(masks, maps, strict=True))
    binned = metrics.au_pro_binned(pairs, float(maps.min()), float(maps.max()), bins=20_000)
    assert binned == pytest.approx(exact, abs=2e-3)


def test_binned_pro_input_errors() -> None:
    with pytest.raises(ValueError, match="differ"):
        metrics.pro_curve_binned([(np.zeros((2, 2), bool), np.zeros((2, 3)))], 0, 1)
    with pytest.raises(ValueError, match="defect region"):
        metrics.pro_curve_binned([(np.zeros((2, 2), bool), np.zeros((2, 2)))], 0, 1)
    with pytest.raises(ValueError, match="defect-free"):
        metrics.pro_curve_binned([(np.ones((2, 2), bool), np.zeros((2, 2)))], 0, 1)
