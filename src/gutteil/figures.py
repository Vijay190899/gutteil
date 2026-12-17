"""Figures: failure-case heatmaps (PNG) and the README results chart (SVG).

Colours follow one rule set: anomaly maps use a single-hue sequential ramp (light = low,
dark = high), the threshold is one contour in a contrasting hue, and the results chart uses
one hue per panel on an explicit light surface so it reads on GitHub's light and dark themes.
"""

from __future__ import annotations

import json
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
# Matplotlib measures text with its bundled DejaVu Sans; the SVG then names the same font
# stack as the banner so browsers render it in the system sans.
FONT = ["DejaVu Sans"]
SVG_FONT_STACK = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"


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


def _panel(
    ax: Any,
    names: list[str],
    rows: list[dict[str, float]],
    color: str,
    title: str,
    xmax: float,
    ref: float | None,
) -> None:
    y = np.arange(len(names))[::-1]
    est = np.array([r["estimate"] for r in rows]) * 100
    lo = np.array([r["ci_low"] for r in rows]) * 100
    hi = np.array([r["ci_high"] for r in rows]) * 100
    ax.hlines(y, lo, hi, color=color, linewidth=2, capstyle="round")
    ax.scatter(est, y, s=40, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
    if ref is not None:
        ax.axvline(ref, color=INK_2, linewidth=1)
        ax.text(ref, len(names) - 0.45, f" α = {ref:g} %", color=INK_2, fontsize=8, va="bottom")
    ax.axhline(0.5, color=AXIS, linewidth=1)  # separates the pooled row from the categories
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.7, len(names) + 0.2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=INK)
    ax.set_title(title, color=INK, loc="left", fontsize=10, fontweight="bold")
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel("% of test images, 95 % CI", color=INK_2)


def results_figure(results_json: Path, out_svg: Path, alpha_tag: str = "a01") -> None:
    """Per-category false-reject and escape rates at one alpha, from a committed results file."""
    data = json.loads(results_json.read_text(encoding="utf-8"))
    cats = data["categories"]
    order = sorted(cats, key=lambda c: c[f"alpha_{alpha_tag}"]["escape"]["estimate"], reverse=True)
    names = [c["category"] for c in order]
    frr = [c[f"alpha_{alpha_tag}"]["frr"] for c in order]
    esc = [c[f"alpha_{alpha_tag}"]["escape"] for c in order]
    alpha = order[0][f"alpha_{alpha_tag}"]["alpha"] * 100
    overall = data["overall"][f"alpha_{alpha_tag}"]
    names.append("all (pooled)")
    frr.append(overall["frr_micro"])
    esc.append(overall["escape_micro"])
    frr_max = max(10.0, max(r["ci_high"] for r in frr) * 100 * 1.1)
    with plt.rc_context({"font.family": FONT, "font.size": 9, "svg.fonttype": "none"}):
        fig, (a1, a2) = plt.subplots(
            1, 2, figsize=(10, 0.36 * len(names) + 1.6), dpi=100, facecolor=SURFACE, sharey=True
        )
        _panel(
            a1, names, frr, SERIES_BLUE, "False-reject rate (good parts scrapped)", frr_max, alpha
        )
        _panel(a2, names, esc, SERIES_ORANGE, "Escape rate (defects shipped)", 100.0, None)
        meta = data["meta"]
        fig.suptitle(
            f"PatchCore + split-conformal threshold at α = {alpha:g} %, VisA test split, "
            f"mean of seeds {meta['seeds']} (git {meta['git_sha'][:7]})",
            color=INK,
            fontsize=10,
            x=0.01,
            ha="left",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, facecolor=SURFACE, metadata={"Date": None})
        plt.close(fig)
    text = out_svg.read_text(encoding="utf-8")
    text = text.replace("'DejaVu Sans'", SVG_FONT_STACK).replace('"DejaVu Sans"', SVG_FONT_STACK)
    out_svg.write_text(text, encoding="utf-8")
