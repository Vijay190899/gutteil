"""Part region (ROI): where a part can be, learned from good fit images only.

A station camera looks at a fixture; anything outside the area where parts sit is background,
and a speck of dust there should not reject a good part. VisA has no fixture masks, so the ROI
is estimated per category from the fit images (never calibration or test images):

1. Background colour: median of the pixels in an 8-pixel frame around all fit images.
2. Foreground of one image: colour distance to the background above the image's Otsu
   threshold, cleaned with a 3 x 3 opening.
3. ROI: pixels that are foreground in at least 1 % of fit images, holes filled, dilated by a
   16-pixel disc (two patch strides at 256 px) so that defects on a part's edge stay inside.
4. Patch mask: a patch of the 32 x 32 grid is inside if any of its pixels is.

The rule and its parameters were fixed on training images before any test result was looked
at (EXP-004). Scores outside the ROI are set to zero, so they can never set the image score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage

Image = npt.NDArray[np.uint8]
Mask = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class RoiConfig:
    """Pre-registered parameters of the ROI rule (EXP-004)."""

    border_px: int = 8
    min_fraction: float = 0.01
    dilate_px: int = 16
    open_px: int = 3

    def to_dict(self) -> dict[str, Any]:
        """Flat dictionary for logging."""
        return asdict(self)


def otsu_threshold(values: npt.NDArray[np.floating[Any]], bins: int = 256) -> float:
    """Threshold that maximises the between-class variance of a 1-D sample."""
    hist, edges = np.histogram(values, bins=bins)
    if hist.sum() == 0:
        raise ValueError("no values")
    p = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(p * centres)
    total = cum_mean[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = cum_mean / w0
        m1 = (total - cum_mean) / w1
        between = w0 * w1 * (m0 - m1) ** 2
    between = np.nan_to_num(between)
    return float(centres[int(np.argmax(between))])


def background_colour(images: Sequence[Image], border_px: int) -> npt.NDArray[np.float64]:
    """Median RGB of the border frame over all images."""
    if not images:
        raise ValueError("need at least one image")
    b = border_px
    frames = [
        np.concatenate(
            [
                im[:b].reshape(-1, 3),
                im[-b:].reshape(-1, 3),
                im[:, :b].reshape(-1, 3),
                im[:, -b:].reshape(-1, 3),
            ]
        )
        for im in images
    ]
    out: npt.NDArray[np.float64] = np.median(np.concatenate(frames), axis=0).astype(np.float64)
    return out


def foreground(image: Image, bg: npt.NDArray[np.float64], open_px: int = 3) -> Mask:
    """Pixels whose colour differs from the background by more than the Otsu threshold."""
    dist = np.linalg.norm(image.astype(np.float64) - bg, axis=2)
    fg = dist > otsu_threshold(dist.ravel())
    if open_px > 1:
        fg = ndimage.binary_opening(fg, structure=np.ones((open_px, open_px), dtype=bool))
    return np.asarray(fg, dtype=bool)


def _disc(radius: int) -> Mask:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return np.asarray(yy**2 + xx**2 <= radius**2, dtype=bool)


DEFAULT_ROI = RoiConfig()


def category_roi(fit_images: Sequence[Image], cfg: RoiConfig = DEFAULT_ROI) -> Mask:
    """The ROI of one category from its good fit images."""
    bg = background_colour(fit_images, cfg.border_px)
    freq = np.mean([foreground(im, bg, cfg.open_px) for im in fit_images], axis=0)
    roi = ndimage.binary_fill_holes(freq >= cfg.min_fraction)
    if cfg.dilate_px > 0:
        roi = ndimage.binary_dilation(roi, structure=_disc(cfg.dilate_px))
    roi = np.asarray(roi, dtype=bool)
    if not roi.any():  # nothing separable from the background: keep the whole image
        roi = np.ones_like(roi)
    return roi


def patch_mask(roi: Mask, grid: tuple[int, int]) -> npt.NDArray[np.float32]:
    """1.0 for patches of a (h, w) grid that contain any ROI pixel, else 0.0."""
    h, w = grid
    rows = np.array_split(np.arange(roi.shape[0]), h)
    cols = np.array_split(np.arange(roi.shape[1]), w)
    out = np.zeros((h, w), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            out[i, j] = float(roi[np.ix_(r, c)].any())
    return out


def inside_fraction(defect: Mask, roi: Mask) -> float:
    """Share of a defect's pixels that lie inside the ROI (1.0 for an empty defect)."""
    n = int(defect.sum())
    return 1.0 if n == 0 else float((defect & roi).sum() / n)
