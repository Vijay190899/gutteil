"""Failure-case heatmaps (PNG) saved by the evaluation pipeline.

The README and experiment charts live in ``gutteil.charts``.

Colours follow one rule set: anomaly maps use a single-hue sequential ramp (light = low,
dark = high), the threshold is one contour in a contrasting hue, and the results chart uses
one hue per panel on an explicit light surface so it reads on GitHub's light and dark themes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# Sequential blue ramp, steps 100 -> 700.
_BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIAL = LinearSegmentedColormap.from_list("gutteil_blue", _BLUE_RAMP)
SERIES_BLUE = "#257de0"
SERIES_ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
# Matplotlib's bundled DejaVu Sans renders the same on every platform (FAIL-005).
FONT = ["DejaVu Sans"]


def save_case_png(
    path: Path,
    *,
    image: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
    anomaly_map: npt.NDArray[np.floating[Any]],
    threshold: float,
    title: str,
) -> None:
    """Three small panels: the part with its true defect outline, the map, the map over the part.

    The map is scaled so 1.0 equals the reject threshold (0 to 2 shown); the contour marks
    where the smoothed map crosses the threshold.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rel = np.clip(anomaly_map / threshold, 0.0, 2.0)
    with plt.rc_context({"font.family": FONT, "font.size": 7}):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), dpi=90, facecolor=SURFACE)
        axes[0].imshow(image)
        if mask.any():
            axes[0].contour(mask, levels=[0.5], colors=[SERIES_ORANGE], linewidths=1.6)
        axes[0].set_title("part + true defect", color=INK_2)
        im = axes[1].imshow(rel, cmap=SEQUENTIAL, vmin=0.0, vmax=2.0)
        axes[1].contour(rel, levels=[1.0], colors=[SERIES_ORANGE], linewidths=1.6)
        axes[1].set_title("score / threshold", color=INK_2)
        axes[2].imshow(image)
        axes[2].imshow(rel, cmap=SEQUENTIAL, vmin=0.0, vmax=2.0, alpha=0.55)
        axes[2].set_title("overlay", color=INK_2)
        for ax in axes:
            ax.set_axis_off()
        cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
        cbar.ax.tick_params(labelsize=6, colors=INK_2)
        cbar.outline.set_visible(False)
        fig.suptitle(title, color=INK, fontsize=8)
        fig.savefig(path, facecolor=SURFACE)
        plt.close(fig)
    compress_png(path)


def compress_png(path: Path, colours: int = 128) -> None:
    """Re-save a PNG with an adaptive palette (about a third of the size, fine for a figure)."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    palette = rgb.quantize(
        colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    palette.save(path, optimize=True)
