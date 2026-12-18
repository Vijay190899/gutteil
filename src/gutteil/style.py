"""House style for every Gutteil chart: one type scale, fixed colours, pixel-exact layout.

All charts are 960 units wide (the SVG viewBox), with 32 units of padding on every side, an
explicit light background with 12-unit rounded corners, and text in the font stack
``Inter, 'Segoe UI', Helvetica, Arial, sans-serif``. Matplotlib lays text out with the vendored
Inter; the saved SVG names the whole stack so browsers without Inter fall back gracefully.

Type scale: title 20 bold, subtitle 14, axis titles / row labels / legend / ticks 13, value
columns and footer 12. Nothing smaller than 12.

Colour identities (validated with the dataviz palette checker on white):
false-reject rate blue, escape rate orange; PyTorch on the GPU yellow, ONNX Runtime FP32 aqua,
ONNX Runtime INT8 violet. Everything else uses the two inks and greys.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

WIDTH = 960
PAD = 32
FONT_STACK = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
# Inter (SIL OFL 1.1) is vendored in gutteil/fonts and registered with matplotlib, so raster
# figures use the house font and render identically on every platform.
FONT_DIR = Path(__file__).parent / "fonts"
for _ttf in sorted(FONT_DIR.glob("Inter-*.ttf")):
    font_manager.fontManager.addfont(str(_ttf))
MEASURE_FONT = "Inter"
BOLD = 600  # Inter SemiBold

TITLE, SUBTITLE, LABEL, TICK, VALUE, FOOTER = 20, 14, 13, 13, 12, 12

FRR = "#257de0"
ESCAPE = "#f47230"
GPU = "#f2a600"
FP32 = "#00b894"
INT8 = "#6a4ce2"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
RULE = "#c2c2c2"
SURFACE = "#ffffff"
SERIES = (FRR, ESCAPE, GPU, FP32, INT8)
PALETTE = frozenset({*SERIES, INK, INK_2, GRID, RULE, SURFACE})

THIN = " "  # thin space before %
MINUS = "−"

RC: dict[str, Any] = {
    "font.family": [MEASURE_FONT],
    "font.size": LABEL,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.labelsize": LABEL,
    "axes.edgecolor": RULE,
    "axes.linewidth": 1,
    "axes.facecolor": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": True,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 1,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": TICK,
    "ytick.labelsize": TICK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "butt",
    "legend.frameon": False,
    "figure.facecolor": "none",
    "savefig.facecolor": "none",
    "svg.fonttype": "none",
    "svg.hashsalt": "gutteil",
}


def pct(x: float, digits: int = 1) -> str:
    """'1.2' for 0.012 (the % sign goes in headers and axis titles)."""
    return f"{x * 100:.{digits}f}"


def signed(x: float, digits: int = 1) -> str:
    """Signed number with a true minus sign."""
    s = f"{x:+.{digits}f}"
    return s.replace("-", MINUS)


def nice_step(span: float, target: int = 5) -> float:
    """A step of 1, 2, 2.5 or 5 x 10^n giving about ``target`` intervals over ``span``."""
    import math  # noqa: PLC0415

    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """4-6 ticks at a nice step, the last one at or above ``hi``."""
    import math  # noqa: PLC0415

    step = nice_step(hi - lo, target)
    start = math.floor(lo / step + 1e-9) * step
    ticks = [round(start, 10)]
    while ticks[-1] < hi - 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


@dataclass
class LegendItem:
    """One legend entry: a marker or line sample in a colour, with a label."""

    label: str
    color: str
    marker: str | None = "o"
    filled: bool = True
    line: bool = False
    band: bool = False
    chip: bool = False  # a solid colour square: identity by colour only


def header_height(n_subtitle: int, legend: bool) -> float:
    """The y below the header block drawn by ``Canvas.header``."""
    y = PAD + TITLE * 0.8 + min(n_subtitle, 2) * (SUBTITLE + 8)
    if legend:
        y += LABEL + 14
    return y + 14


def canvas_height(last_content_y: float) -> int:
    """Canvas height that puts the footer 30 px below the content and 32 px from the edge."""
    footer_baseline = last_content_y + 30
    return math.ceil(footer_baseline + PAD - FOOTER * 0.3)


class Canvas:
    """A 960-wide figure addressed in pixels from the top-left corner."""

    def __init__(self, height: int) -> None:
        self.height = height
        self.fig: Figure = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=72)
        self._renderer = self.fig.canvas.get_renderer()  # type: ignore[attr-defined]

    # -- coordinates ---------------------------------------------------------------
    def axes(self, x: float, y: float, w: float, h: float) -> Axes:
        """Axes whose plot area spans x..x+w, y..y+h (pixels, y down)."""
        return self.fig.add_axes((x / WIDTH, 1 - (y + h) / self.height, w / WIDTH, h / self.height))

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: int = LABEL,
        *,
        weight: str | int = "normal",
        color: str = INK,
        ha: str = "left",
    ) -> Text:
        """Text whose baseline sits at pixel row ``y``."""
        return self.fig.text(
            x / WIDTH,
            1 - y / self.height,
            s,
            fontsize=size,
            fontweight=weight,
            color=color,
            ha=ha,
            va="baseline",
        )

    def width_of(self, s: str, size: int, weight: str | int = "normal") -> float:
        """Rendered width in pixels (DejaVu metrics)."""
        t = self.fig.text(0, 0, s, fontsize=size, fontweight=weight)
        w = float(t.get_window_extent(self._renderer).width)
        t.remove()
        return w

    # -- furniture -----------------------------------------------------------------
    def header(
        self, title: str, subtitle: Sequence[str], legend: Sequence[LegendItem] = ()
    ) -> float:
        """Title, up to two subtitle lines and a one-row legend; returns the next free y."""
        y = PAD + TITLE * 0.8
        self.text(PAD, y, title, TITLE, weight=BOLD)
        for line in subtitle[:2]:
            y += SUBTITLE + 8
            self.text(PAD, y, line, SUBTITLE, color=INK_2)
        if legend:
            y += LABEL + 14
            self.legend_row(PAD, y, legend)
        return y + 14

    def legend_row(
        self, x: float, baseline: float, items: Sequence[LegendItem], gap: float = 28
    ) -> None:
        """Legend items in one row, evenly spaced, marker samples 16 px wide."""
        ax = self.axes(0, 0, WIDTH, self.height)
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(self.height, 0)
        ax.set_axis_off()
        cy = baseline - LABEL * 0.35
        for item in items:
            if item.band:
                ax.add_patch(
                    mpl.patches.Rectangle(
                        (x, cy - 6), 16, 12, facecolor=item.color, alpha=0.22, linewidth=0
                    )
                )
            if item.chip:
                ax.add_patch(
                    mpl.patches.FancyBboxPatch(
                        (x + 2, cy - 6),
                        12,
                        12,
                        boxstyle="round,pad=0,rounding_size=2",
                        facecolor=item.color,
                        linewidth=0,
                    )
                )
            if item.line:
                ax.plot([x, x + 16], [cy, cy], color=item.color, linewidth=2)
            if item.marker:
                ax.plot(
                    [x + 8],
                    [cy],
                    marker=item.marker,
                    markersize=9,
                    markeredgewidth=2,
                    markeredgecolor=item.color,
                    markerfacecolor=item.color if item.filled else SURFACE,
                    linestyle="none",
                    clip_on=False,
                )
            self.text(x + 22, baseline, item.label, LABEL, color=INK)
            x += 22 + self.width_of(item.label, LABEL) + gap

    def footer(self, source: str) -> None:
        """Source line at the bottom-left."""
        self.text(PAD, self.height - PAD + FOOTER * 0.3, source, FOOTER, color=INK_2)

    def save_svg(self, out: Path, title: str, desc: str) -> None:
        """Write the SVG with a rounded background, accessible title and description."""
        buf = io.StringIO()
        self.fig.savefig(buf, format="svg", metadata={"Date": None})
        plt.close(self.fig)
        svg = buf.getvalue()
        # One font rule for the whole file instead of a family on every text element.
        svg = svg.replace(f"font-family: '{MEASURE_FONT}'; ", "")
        svg = svg.replace(f"'{MEASURE_FONT}'", FONT_STACK)
        svg = re.sub(
            r'width="([\d.]+)pt" height="([\d.]+)pt"', r'width="\1" height="\2"', svg, count=1
        )
        # Two decimals are sub-pixel at this size and keep files small.
        svg = re.sub(
            r'="([^"]*)"',
            lambda m: '="' + re.sub(r"(\d+\.\d{2})\d+", r"\1", m.group(1)) + '"',
            svg,
        )  # attribute values only; visible text keeps its digits
        svg = re.sub(r"\n\s+", "\n", svg)  # drop indentation
        svg = re.sub(r'd="([^"]*)"', lambda m: 'd="' + " ".join(m.group(1).split()) + '"', svg)
        start = svg.index("<svg")
        end = svg.index(">", start) + 1
        tag = svg[start : end - 1] + ' role="img" aria-labelledby="chart-title chart-desc">'
        extra = (
            f'\n <title id="chart-title">{escape(title)}</title>'
            f'\n <desc id="chart-desc">{escape(desc)}</desc>'
            f"\n <style>text {{ font-family: {FONT_STACK}; }}</style>"
            f'\n <rect x="0" y="0" width="{WIDTH}" height="{self.height}" rx="12" ry="12" '
            f'fill="{SURFACE}"/>'
        )
        svg = svg[:start] + tag + extra + svg[end:]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg, encoding="utf-8")


@contextmanager
def house_style() -> Iterator[None]:
    """Apply the rcParams for the duration of one chart."""
    with plt.rc_context(RC):  # type: ignore[arg-type]
        yield


def value_axis(ax: Axes, ticks: Sequence[float], labels: Sequence[str] | None = None) -> None:
    """Horizontal value axis: nice ticks, vertical gridlines, baseline only."""
    ax.set_xticks(list(ticks))
    if labels is not None:
        ax.set_xticklabels(list(labels))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_yticks([])


def marker_handle(color: str, marker: str, filled: bool) -> Line2D:
    """A legend-compatible marker sample (kept for callers that need matplotlib handles)."""
    return Line2D(
        [],
        [],
        marker=marker,
        linestyle="none",
        markersize=9,
        markeredgewidth=2,
        markeredgecolor=color,
        markerfacecolor=color if filled else SURFACE,
    )
