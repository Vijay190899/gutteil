from __future__ import annotations

import numpy as np
import pytest
import torch

from gutteil.patchcore import PatchCoreScorer
from gutteil.roi import (
    RoiConfig,
    background_colour,
    category_roi,
    foreground,
    inside_fraction,
    otsu_threshold,
    patch_mask,
)


def _scene(rng: np.random.Generator, x: int, y: int) -> np.ndarray:
    img = np.full((64, 64, 3), 30, dtype=np.uint8) + rng.integers(0, 6, (64, 64, 3), dtype=np.uint8)
    img[y : y + 16, x : x + 16] = [220, 200, 180]  # the part
    return img


def test_otsu_separates_two_modes() -> None:
    values = np.concatenate([np.full(100, 1.0), np.full(100, 9.0)])
    assert 1.0 < otsu_threshold(values) < 9.0
    with pytest.raises(ValueError, match="no values"):
        otsu_threshold(np.array([]))


def test_foreground_and_roi_cover_where_parts_appear() -> None:
    rng = np.random.default_rng(0)
    imgs = [_scene(rng, 20 + dx, 22) for dx in (-2, 0, 2)]
    bg = background_colour(imgs, 4)
    assert np.all(bg < 40)
    fg = foreground(imgs[1], bg)
    assert fg[30, 28]
    assert not fg[2, 2]
    roi = category_roi(imgs, RoiConfig(border_px=4, dilate_px=4))
    assert roi[30, 28]
    assert not roi[2, 2]
    assert not roi[60, 60]
    assert roi[22, 16]  # dilation reaches past the part's edge
    assert patch_mask(roi, (8, 8))[3, 3] == 1.0
    assert patch_mask(roi, (8, 8))[0, 0] == 0.0
    with pytest.raises(ValueError, match="at least one"):
        background_colour([], 4)


def test_roi_falls_back_to_whole_image_when_nothing_separates() -> None:
    flat = [np.full((32, 32, 3), 100, dtype=np.uint8)] * 3
    assert category_roi(flat, RoiConfig(border_px=2, dilate_px=0)).all()


def test_inside_fraction() -> None:
    roi = np.zeros((4, 4), bool)
    roi[:2] = True
    defect = np.zeros((4, 4), bool)
    defect[1:3, 0] = True
    assert inside_fraction(defect, roi) == 0.5
    assert inside_fraction(np.zeros((4, 4), bool), roi) == 1.0


def test_scorer_zeroes_scores_outside_roi() -> None:
    torch.manual_seed(0)
    bank = torch.randn(10, 4)
    emb = torch.randn(1, 4, 2, 2) + 5.0  # far from the bank everywhere
    roi = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    plain = PatchCoreScorer(bank, image_size=8).patch_scores(emb)
    masked = PatchCoreScorer(bank, image_size=8, roi=roi).patch_scores(emb)
    assert float(masked[0, 0, 0]) == pytest.approx(float(plain[0, 0, 0]))
    assert float(masked[0, 1, 1]) == 0.0
    with pytest.raises(ValueError, match="does not match"):
        PatchCoreScorer(bank, image_size=8, roi=torch.ones(3, 3)).patch_scores(emb)
    with pytest.raises(ValueError, match="patch mask"):
        PatchCoreScorer(bank, image_size=8, roi=torch.ones(3))
