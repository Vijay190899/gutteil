"""Result charts, rendered from committed results files only (``gutteil figures``).

Every chart follows ``gutteil.style``: 960 wide, 32 padding, one type scale, fixed colours,
titles that state the finding (computed from the data), a source footer, and an accessible
title and description. ``gutteil figures --check`` re-renders into a scratch directory and fails
if a committed chart differs; CI runs it.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from gutteil import style as st
from gutteil.style import (
    ESCAPE,
    FP32,
    FRR,
    GPU,
    INK,
    INK_2,
    INT8,
    LABEL,
    PAD,
    RULE,
    SURFACE,
    THIN,
    VALUE,
    WIDTH,
    Canvas,
    LegendItem,
    house_style,
    nice_ticks,
    pct,
)

ROW = 28  # px between rows in dot plots
ALPHA_STYLE = {"a01": ("o", True), "a05": ("s", False)}


@dataclass(frozen=True)
class Chart:
    """One chart: output file, the results files it reads, and its renderer."""

    name: str
    sources: tuple[str, ...]
    render: Callable[[Path, Path], None]


def _load(results: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((results / name).read_text(encoding="utf-8"))
    return data


def _footer(meta: dict[str, Any], *files: str) -> str:
    fp = (meta.get("data_fingerprint") or {}).get("combined", "?")
    sha = str(meta.get("git_sha", "?"))[:7]
    return f"Source: {' + '.join('results/' + f for f in files)} · code {sha} · VisA {fp}"


def _dot(ax: Any, x: float, y: float, color: str, marker: str, filled: bool) -> None:
    ax.plot(
        [x],
        [y],
        marker=marker,
        markersize=10 if marker == "o" else 9,
        markeredgewidth=2,
        markeredgecolor=color,
        markerfacecolor=color if filled else SURFACE,
        linestyle="none",
        zorder=4,
    )


def _whisker(ax: Any, lo: float, hi: float, y: float, color: str, px_per_unit: float) -> bool:
    """A CI whisker with 6 px caps as one path; skipped when narrower than the marker."""
    if (hi - lo) * px_per_unit < 10:
        return False
    nan = float("nan")
    ax.plot(
        [lo, hi, nan, lo, lo, nan, hi, hi],
        [y, y, nan, y - 3, y + 3, nan, y - 3, y + 3],
        color=color,
        linewidth=2,
        zorder=3,
        solid_capstyle="butt",
    )
    return True


def _xlim(ticks: list[float]) -> tuple[float, float]:
    """Axis limits with a small margin so markers on the first tick are not clipped."""
    span = ticks[-1] - ticks[0]
    return ticks[0] - 0.03 * span, ticks[-1] + 0.01 * span


def _row_frame(ax: Any, ticks: list[float], y0: float, y1: float) -> None:
    ax.set_xlim(*_xlim(ticks))
    ax.set_ylim(y1, y0)  # pixel rows, y grows downwards
    ax.set_yticks([])


# --------------------------------------------------------------------------------------
# 1. Hero: false-reject and escape rate per category (README)
# --------------------------------------------------------------------------------------


def hero_chart(results: Path, out: Path) -> None:
    """FRR and escape rate at alpha 1 % and 5 %, categories sorted by escape at 1 %."""
    data = _load(results, "EXP-001.json")
    ov = data["overall"]
    cats = sorted(data["categories"], key=lambda c: -c["alpha_a01"]["escape"]["estimate"])
    f1, f5 = ov["alpha_a01"]["frr_micro"], ov["alpha_a05"]["frr_micro"]
    e1, e5 = ov["alpha_a01"]["escape_micro"], ov["alpha_a05"]["escape_micro"]
    holds = f1["ci_low"] <= 0.01 and f5["ci_low"] <= 0.05
    title = (
        "Pooled, the false-reject budget holds; the price is escapes"
        if holds
        else "Pooled, the false-reject budget is broken"
    )
    subtitle = [
        f"PatchCore + split-conformal threshold, 12 VisA categories × 3 seeds; "
        f"{f1['n']} good and {e1['n']:,} defective test images.",
        "Points: seed means. Whiskers: 95 % cluster-bootstrap CI over images, hidden when "
        "narrower than the point.",
    ]
    legend = [
        LegendItem(f"α = 1{THIN}%", INK, "o", True),
        LegendItem(f"α = 5{THIN}%", INK, "s", False),
        LegendItem("false-reject rate", FRR, None, chip=True),
        LegendItem("escape rate", ESCAPE, None, chip=True),
    ]
    exch = _load(results, "EXP-001-exchangeability.json")["categories"]
    # Flag a category when its false-reject rate is above both budgets and the exact tail test
    # rejects exchangeability of good test and calibration scores (p < 0.01 on some seed).
    broken = [
        c["category"]
        for c in cats
        if c["alpha_a01"]["frr"]["estimate"] > 0.01
        and c["alpha_a05"]["frr"]["estimate"] > 0.05
        and min(p for t in exch[c["category"]]["tail"].values() for p in t["p"]) < 0.01
    ]
    rows: list[dict[str, Any]] = []
    for c in cats:
        flag = c["category"] in broken
        rows.append(
            {
                "label": c["category"] + (" *" if flag else ""),
                "n": f"{c['n_test_good']} · {c['n_test_defective']}",
                "a01": c["alpha_a01"],
                "a05": c["alpha_a05"],
                "bold": False,
                "flag": flag,
            }
        )
    rows.append(
        {
            "label": "all, pooled",
            "n": f"{f1['n']} · {e1['n']:,}",
            "a01": {"frr": f1, "escape": e1},
            "a05": {"frr": f5, "escape": e5},
            "bold": True,
            "flag": False,
        }
    )
    notes = []
    for cat in broken:
        tail = exch[cat]["tail"]["0.01"]
        i = int(np.argmin(tail["p"]))
        p = tail["p"][i]
        notes.append(
            f"* {cat}: good test images score higher than calibration images in the tail "
            f"(exact exchangeability test p = {p:.1g}, seed {exch[cat]['seeds'][i]}, α = 1{THIN}%)."
        )
    desc = (
        "Dot plot with 95 % intervals. Rows: 12 VisA categories sorted by escape rate at alpha "
        f"1 %, then the pooled result. Left panel: false-reject rate with reference lines at "
        f"1 % and 5 %; right panel: escape rate; filled circles alpha 1 %, hollow squares "
        f"alpha 5 %. Pooled: false-reject rate {pct(f1['estimate'])} % at alpha 1 % and "
        f"{pct(f5['estimate'])} % at 5 %; escape rate {pct(e1['estimate'])} % and "
        f"{pct(e5['estimate'])} %."
    )
    _rate_dot_plot(
        out,
        title,
        subtitle,
        legend,
        rows,
        notes,
        _footer(data["meta"], "EXP-001.json", "EXP-001-exchangeability.json"),
        desc,
        HERO_LAYOUT,
    )


HERO_LAYOUT = {
    "frr_x": 214,
    "frr_w": 214,
    "esc_x": 452,
    "esc_w": 248,
    "col_frr": 718,
    "col_esc": 822,
}
GATE_LAYOUT = {
    "frr_x": 214,
    "frr_w": 196,
    "esc_x": 434,
    "esc_w": 204,
    "col_frr": 656,
    "col_esc": 762,
    "col_gate": WIDTH - PAD,  # right edge of the header; the mark sits under its centre
    "gate_mark_inset": 37,
    "frr_tick_target": 5,
}


def _rate_dot_plot(
    out: Path,
    title: str,
    subtitle: list[str],
    legend: list[LegendItem],
    rows: list[dict[str, Any]],
    notes: list[str],
    footer: str,
    desc: str,
    layout: dict[str, int],
) -> None:
    """Per-category dot plot: FRR and escape panels, alpha 1 % values, optional gate column."""
    x_name, x_n_right = PAD, 196
    frr_x, frr_w = layout["frr_x"], layout["frr_w"]
    esc_x, esc_w = layout["esc_x"], layout["esc_w"]
    col_frr, col_esc = layout["col_frr"], layout["col_esc"]
    col_gate = layout.get("col_gate")
    with house_style():
        n_rows = len(rows)
        top_rows = st.header_height(2, True) + 40
        ys = [top_rows + 10 + i * ROW for i in range(n_rows - 1)]
        ys.append(ys[-1] + ROW + 16)
        y_end = ys[-1] + 14
        y_notes = y_end + 19 + 26
        canvas_h = st.canvas_height(y_notes + 18 * (len(notes) - 1) if notes else y_end + 19)
        cv = Canvas(canvas_h)
        cv.header(title, subtitle, legend)
        for i, note in enumerate(notes):
            cv.text(PAD, y_notes + 18 * i, note, VALUE, color=INK_2)
        # Column headers.
        hy = top_rows - 20
        cv.text(x_n_right, hy, "good · def.", VALUE, color=INK_2, ha="right")
        cv.text(frr_x, hy, "False-reject rate (%)", LABEL, color=INK)
        cv.text(esc_x, hy, "Escape rate (%)", LABEL, color=INK)
        cv.text(col_frr, hy, f"FRR at 1{THIN}%", VALUE, color=INK_2)
        cv.text(col_esc, hy, f"escape at 1{THIN}%", VALUE, color=INK_2)
        if col_gate is not None:
            cv.text(col_gate, hy, f"gate at 1{THIN}%", VALUE, color=INK_2, ha="right")
        frr_hi = max(
            8.0,
            max(r[t]["frr"]["ci_high"] for r in rows for t in ("a01", "a05")) * 100,
        )
        frr_ticks = nice_ticks(0, frr_hi, layout.get("frr_tick_target", 4))
        esc_ticks = [0.0, 25.0, 50.0, 75.0, 100.0]
        panels = []
        for x, w, metric, color, ticks in (
            (frr_x, frr_w, "frr", FRR, frr_ticks),
            (esc_x, esc_w, "escape", ESCAPE, esc_ticks),
        ):
            ax = cv.axes(x, top_rows - 4, w, y_end - top_rows + 4)
            _row_frame(ax, ticks, top_rows - 4, y_end)
            st.value_axis(ax, ticks, [f"{t:g}" for t in ticks])
            lo, hi = _xlim(ticks)
            panels.append((ax, w / (hi - lo), metric, color))
        frr_ax = panels[0][0]
        for a in (1, 5):
            frr_ax.axvline(a, color=INK_2, linewidth=1, zorder=1, clip_on=False)
        lo, hi = _xlim(frr_ticks)

        def frr_px(v: float) -> float:
            return frr_x + frr_w * (v - lo) / (hi - lo)

        cv.text(frr_px(1), top_rows - 2, f"1{THIN}%", VALUE, color=INK_2, ha="center")
        cv.text(frr_px(5), top_rows - 2, f"5{THIN}%", VALUE, color=INK_2, ha="center")
        for row, y in zip(rows, ys, strict=True):
            weight: int | str = st.BOLD if row["bold"] or row["flag"] else "normal"
            cv.text(x_name, y + 5, row["label"], LABEL, weight=weight)
            cv.text(x_n_right, y + 5, row["n"], VALUE, color=INK_2, ha="right")
            for ax, ppu, metric, color in panels:
                for tag, dy in (("a01", -5), ("a05", 5)):
                    iv = row[tag][metric]
                    marker, filled = ALPHA_STYLE[tag]
                    _whisker(ax, iv["ci_low"] * 100, iv["ci_high"] * 100, y + dy, color, ppu)
                    _dot(ax, iv["estimate"] * 100, y + dy, color, marker, filled)
            digits = 1 if row["bold"] else 0
            for col, metric in ((col_frr, "frr"), (col_esc, "escape")):
                iv = row["a01"][metric]
                txt = (
                    f"{pct(iv['estimate'], digits)} "
                    f"[{pct(iv['ci_low'], digits)}, {pct(iv['ci_high'], digits)}]"
                )
                strong = row["bold"] or (row["flag"] and metric == "frr")
                cv.text(
                    col,
                    y + 5,
                    txt,
                    VALUE,
                    weight=st.BOLD if strong else "normal",
                    color=INK if strong else INK_2,
                )
            if col_gate is not None and row.get("gate"):
                cv.text(
                    col_gate - layout["gate_mark_inset"],
                    y + 5,
                    row["gate"],
                    LABEL,
                    weight=st.BOLD if row["flag"] else "normal",
                    color=INK if row["flag"] else INK_2,
                    ha="center",
                )
        sep = ys[-1] - ROW / 2 - 8
        line_ax = cv.axes(0, 0, WIDTH, canvas_h)
        line_ax.set_xlim(0, WIDTH)
        line_ax.set_ylim(canvas_h, 0)
        line_ax.set_axis_off()
        line_ax.plot([x_name, WIDTH - PAD], [sep, sep], color=RULE, linewidth=1)
        cv.footer(footer)
        cv.save_svg(out, title, desc)


# --------------------------------------------------------------------------------------
# 1b. Hero on the adopted pipeline: the per-category gate (README)
# --------------------------------------------------------------------------------------


def gate_chart(results: Path, out: Path) -> None:
    """FRR and escape per category on the adopted pipeline, with the gate verdict at 1 %."""
    data = _load(results, "EXP-005.json")
    cats = data["categories"]
    pooled = data["pooled"]
    names = sorted(cats, key=lambda c: -cats[c]["a01_marginal"]["escape"]["estimate"])
    cert = {
        a: [c for c in names if cats[c][f"{a}_marginal"]["verdict"]["certified"]]
        for a in ("a01", "a05")
    }
    n = len(names)

    def count(k: int) -> str:
        return f"all {n}" if k == n else f"{k} of {n}"

    title = (
        f"False-reject gate: {count(len(cert['a01']))} categories certified at α = 1{THIN}%, "
        f"{count(len(cert['a05']))} at 5{THIN}%"
    )
    f1, e1 = pooled["a01_marginal"]["frr_micro"], pooled["a01_marginal"]["escape_micro"]
    f5, e5 = pooled["a05_marginal"]["frr_micro"], pooled["a05_marginal"]["escape_micro"]
    subtitle = [
        f"PatchCore on the part region, {n} VisA categories × 3 seeds; 95 % CIs, hidden when "
        "narrower than the point.",
        f"Gate at 1{THIN}%: ✓ the false-reject guarantee is certified, ✗ it is not; the gate "
        "says nothing about escapes.",
    ]
    legend = [
        LegendItem(f"α = 1{THIN}%", INK, "o", True),
        LegendItem(f"α = 5{THIN}%", INK, "s", False),
        LegendItem("false-reject rate", FRR, None, chip=True),
        LegendItem("escape rate", ESCAPE, None, chip=True),
    ]
    rows: list[dict[str, Any]] = []
    for c in names:
        a01, a05 = cats[c]["a01_marginal"], cats[c]["a05_marginal"]
        ok = a01["verdict"]["certified"]
        rows.append(
            {
                "label": c + ("" if ok else " *"),
                "n": f"{a01['frr']['n']} · {a01['escape']['n']}",
                "a01": {"frr": a01["frr"], "escape": a01["escape"]},
                "a05": {"frr": a05["frr"], "escape": a05["escape"]},
                "bold": False,
                "flag": not ok,
                "gate": "✓" if ok else "✗",
            }
        )
    rows.append(
        {
            "label": "all, pooled",
            "n": f"{f1['n']} · {e1['n']:,}",
            "a01": {"frr": f1, "escape": e1},
            "a05": {"frr": f5, "escape": e5},
            "bold": True,
            "flag": False,
            "gate": None,
        }
    )
    diag_path = results / "EXP-005-pcb1.json"
    diag = _load(results, diag_path.name) if diag_path.exists() else None
    notes = []
    for c in names:
        verdict = cats[c]["a01_marginal"]["verdict"]
        if verdict["certified"]:
            continue
        bad = [s for s in verdict["seeds"] if s["tail_p"] < 0.01]
        seeds = " and ".join(str(s["seed"]) for s in bad)
        worst = min(bad, key=lambda s: s["tail_p"])
        counts = sorted({s["good_rejected"] for s in bad})
        rejected = " and ".join(str(k) for k in counts)
        notes.append(
            f"* {c}: {rejected} of {worst['n_good']} good parts rejected on seed"
            f"{'s' if len(bad) > 1 else ''} {seeds} at α = 1{THIN}% (exact test p = "
            f"{worst['tail_p']:.1g})."
        )
        if diag is not None and c == "pcb1":
            fr = diag["false_rejects_a01"]
            beside = sum(1 for f in fr if f["peak"] == "background_in_roi")
            notes.append(
                f"  {beside} of its {len(fr)} false rejects peak on the background beside the "
                "board, where EXP-005 finds hairs and fibres."
            )
    desc = (
        "Dot plot with 95 % intervals on the adopted pipeline (part-region ROI). Rows: "
        f"{n} VisA categories sorted by escape rate at alpha 1 %, then the pooled result. Left "
        "panel: false-reject rate with reference lines at 1 % and 5 %; right panel: escape "
        "rate; filled circles alpha 1 %, hollow squares alpha 5 %. Last column: per-category "
        "gate on the false-reject guarantee (not on escapes) at alpha 1 %, "
        f"{len(cert['a01'])} of {n} certified; at 5 %, "
        f"{len(cert['a05'])} of {n}. Pooled: false-reject rate {pct(f1['estimate'])} % at "
        f"alpha 1 % and {pct(f5['estimate'])} % at 5 %; escape rate {pct(e1['estimate'])} % "
        f"and {pct(e5['estimate'])} %."
    )
    sources = ["EXP-005.json"] + (["EXP-005-pcb1.json"] if diag is not None else [])
    _rate_dot_plot(
        out,
        title,
        subtitle,
        legend,
        rows,
        notes,
        _footer(data["meta"], *sources),
        desc,
        GATE_LAYOUT,
    )


# --------------------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------------------


def _overlay(cv: Canvas) -> Any:
    """A full-canvas axes in pixel coordinates for rules and reference marks."""
    ax = cv.axes(0, 0, WIDTH, cv.height)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(cv.height, 0)
    ax.set_axis_off()
    return ax


def _rule(cv: Canvas, x0: float, x1: float, y: float) -> None:
    _overlay(cv).plot([x0, x1], [y, y], color=RULE, linewidth=1, clip_on=False)


# --------------------------------------------------------------------------------------
# 2. Our PatchCore against published numbers (README)
# --------------------------------------------------------------------------------------

PUB_MARKERS = {"visa_paper": "D", "efficientad": "^"}


def published_chart(results: Path, out: Path) -> None:
    """Per-category image AUROC and AU-PRO with seed range; published means in the last row."""
    lit = _load(results, "literature.json")
    per_cat = lit["ours"]["per_category"]
    ours = lit["ours"]["mean"]
    pubs = {p["key"]: p for p in lit["published"]}
    order = sorted(per_cat, key=lambda c: float(np.mean(per_cat[c]["image_auroc_seeds"])))
    vis = pubs["visa_paper"]
    title = (
        f"This PatchCore matches the VisA paper: image AUROC {ours['image_auroc']:.1f} "
        f"vs {vis['image_auroc']:.1f}"
    )
    subtitle = [
        "Per category, seeds 0–2: point = mean, whisker = seed range. Published PatchCore results "
        "are means only.",
        "Settings differ (backbone, resolution, coreset); the AU-PRO gap to Batzner et al. is "
        "not explained (EXP-003).",
    ]
    legend = [
        LegendItem("this repo", INK, "o", True),
        LegendItem("Zou et al. 2022", INK_2, "D", False),
        LegendItem("Batzner et al. 2024", INK_2, "^", False),
    ]
    x_name = PAD
    auc_x, auc_w = 290, 250
    pro_x, pro_w = 566, 210
    col = 796
    summary: list[tuple[str, str, dict[str, Any], str, bool, str, int | str]] = [
        (
            "mean of 12, this repo",
            "WRN-50, 10 % coreset, 256 px, no crop",
            ours,
            "o",
            True,
            INK,
            st.BOLD,
        ),
        (
            "PatchCore in Zou et al. 2022",
            "WRN-50; resolution and coreset not stated",
            pubs["visa_paper"],
            "D",
            False,
            INK_2,
            "normal",
        ),
        (
            "PatchCore in Batzner et al. 2024",
            "WRN-101, 1 % coreset, 224 px, no crop",
            pubs["efficientad"],
            "^",
            False,
            INK_2,
            "normal",
        ),
    ]
    sum_row = 40
    with house_style():
        top = st.header_height(2, True) + 40
        n = len(order)
        ys = [top + 10 + i * ROW for i in range(n)]
        y_mean = ys[-1] + ROW + 16
        y_end = y_mean + (len(summary) - 1) * sum_row + 22
        cv = Canvas(st.canvas_height(y_end + 19))
        cv.header(title, subtitle, legend)
        hy = top - 20
        cv.text(auc_x, hy, "Image AUROC (%)", LABEL)
        cv.text(pro_x, hy, f"AU-PRO to 30{THIN}% FPR (%)", LABEL)
        cv.text(col, hy, "image AUROC", VALUE, color=INK_2)
        auc_ticks = [60.0, 70.0, 80.0, 90.0, 100.0]
        pro_ticks = [75.0, 80.0, 85.0, 90.0, 95.0, 100.0]
        axes = []
        for x, w, ticks in ((auc_x, auc_w, auc_ticks), (pro_x, pro_w, pro_ticks)):
            ax = cv.axes(x, top - 4, w, y_end - top + 4)
            _row_frame(ax, ticks, top - 4, y_end)
            st.value_axis(ax, ticks, [f"{t:g}" for t in ticks])
            lo, hi = _xlim(ticks)
            axes.append((ax, w / (hi - lo)))
        for cat, y in zip(order, ys, strict=True):
            cv.text(x_name, y + 5, cat, LABEL)
            for (ax, ppu), key in zip(axes, ("image_auroc_seeds", "au_pro_seeds"), strict=True):
                vals = np.array(per_cat[cat][key]) * 100
                _whisker(ax, float(vals.min()), float(vals.max()), y, INK, ppu)
                _dot(ax, float(vals.mean()), y, INK, "o", True)
            a = np.array(per_cat[cat]["image_auroc_seeds"]) * 100
            cv.text(col, y + 5, f"{a.mean():.1f} ({a.min():.1f}–{a.max():.1f})", VALUE, color=INK_2)
        for i, (label, note, vals, marker, filled, color, weight) in enumerate(summary):
            sy = y_mean + i * sum_row
            cv.text(x_name, sy + 1, label, LABEL, weight=weight)
            cv.text(x_name, sy + 16, note, VALUE, color=INK_2)
            for (ax, _), key in zip(axes, ("image_auroc", "au_pro"), strict=True):
                if key in vals:
                    _dot(ax, vals[key], sy, color, marker, filled)
            cv.text(
                col,
                sy + 5,
                f"{vals['image_auroc']:.1f}",
                VALUE,
                weight=weight,
                color=INK if weight == st.BOLD else INK_2,
            )
        _rule(cv, x_name, WIDTH - PAD, y_mean - ROW / 2 - 8)
        cv.footer(_footer(lit["meta"], "literature.json"))
        eff = pubs["efficientad"]
        desc = (
            "Dot plot of image AUROC and AU-PRO per VisA category for this PatchCore, with "
            f"the seed range. Mean of 12 categories: image AUROC {ours['image_auroc']:.1f} against "
            f"{vis['image_auroc']:.1f} (VisA paper) and {eff['image_auroc']:.1f} (EfficientAD); "
            f"AU-PRO {ours['au_pro']:.1f} against {eff['au_pro']:.1f} (EfficientAD)."
        )
        cv.save_svg(out, title, desc)


# --------------------------------------------------------------------------------------
# 3. Calibration-set size (README, next to "exactly 99")
# --------------------------------------------------------------------------------------


def calibration_chart(results: Path, out: Path) -> None:
    """Exact 5-95 % band and median of the realised FRR against n, for alpha 1 % and 5 %."""
    cal = _load(results, "calibration-size.json")
    title = f"A 1{THIN}% guarantee needs 99 good images; with 30, the best is 3.2{THIN}%"
    subtitle = [
        "Realised false-reject rate of the split-conformal threshold: exact Beta(n − k + 1, k) "
        "median and 5–95 % band.",
        "Points: EXP-001, one per category and seed, each measured on 50–101 good test images "
        "(so noisier than the band).",
    ]
    legend = [
        LegendItem("median", FRR, None, line=True),
        LegendItem("5–95 % band", FRR, None, band=True),
        LegendItem("EXP-001, category × seed", FRR, "o", False),
        LegendItem("no finite threshold", RULE, None, band=True),
    ]
    panel_w, gap, y_lab = 372, 82, 34
    with house_style():
        top = st.header_height(2, True) + 34
        plot_top = top + 34
        plot_h = 230
        y_end = plot_top + plot_h
        y_note = y_end + 52 + 26
        cv = Canvas(st.canvas_height(y_note))
        cv.header(title, subtitle, legend)
        cv.text(
            PAD,
            y_note,
            "The threshold is the k-th smallest calibration score with k = ceil((n + 1)(1 − α)); "
            "k changes in whole steps, hence the saw-tooth.",
            VALUE,
            color=INK_2,
        )
        for i, tag in enumerate(("a01", "a05")):
            c = cal["curve"][tag]
            alpha = c["alpha"] * 100
            x0 = PAD + y_lab + i * (panel_w + gap)
            cv.text(x0 - y_lab, top, f"Budget α = {alpha:g}{THIN}%", LABEL, weight=st.BOLD)
            cv.text(x0 - y_lab, top + 18, "Realised false-reject rate (%)", VALUE, color=INK_2)
            ax = cv.axes(x0, plot_top, panel_w, plot_h)
            ax.set_xscale("log")
            ax.set_xlim(10, 1000)
            ymax = c["ymax"] * 100
            yticks = nice_ticks(0, ymax, 4)
            ax.set_ylim(0, yticks[-1])
            ax.set_yticks(yticks)
            ax.set_yticklabels([f"{t:g}" for t in yticks])
            ax.tick_params(axis="x", pad=11)  # keeps "10" clear of the y-axis "0"
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            ax.set_xticks([10, 30, 99, 300, 1000])
            ax.set_xticklabels(["10", "30", "99", "300", "1000"])
            ax.minorticks_off()
            n = np.array(c["n"], dtype=float)
            ax.fill_between(
                n,
                np.array(c["q05"]) * 100,
                np.array(c["q95"]) * 100,
                color=FRR,
                alpha=0.22,
                linewidth=0,
            )
            ax.plot(n, np.array(c["q50"]) * 100, color=FRR, linewidth=2)
            ax.axhline(alpha, color=INK_2, linewidth=1)
            ax.text(
                950,
                alpha + yticks[-1] * 0.02,
                f"α = {alpha:g}{THIN}%",
                color=INK_2,
                fontsize=VALUE,
                ha="right",
                va="bottom",
            )
            n_min = c["n_min"]
            ax.axvspan(10, n_min, color=RULE, alpha=0.25, linewidth=0)
            if n_min >= 50:  # only the alpha = 1 % panel has room for the label
                ax.text(
                    math.sqrt(10 * n_min),
                    yticks[-1] * 0.55,
                    f"no threshold below n = {n_min}",
                    color=INK_2,
                    fontsize=VALUE,
                    ha="center",
                    va="center",
                )
            for mark in (30, 99):
                ax.axvline(mark, color=INK_2, linewidth=1)
            pts = cal["realised"]
            ax.plot(
                [r["n_cal"] for r in pts],
                [r[f"frr_{tag}"] * 100 for r in pts],
                marker="o",
                markersize=7,
                markeredgewidth=1.5,
                markeredgecolor=FRR,
                markerfacecolor=SURFACE,
                linestyle="none",
                zorder=4,
            )
            q_end = c["q50"][-1] * 100
            ax.text(
                950,
                q_end - yticks[-1] * 0.03,
                "median",
                color=INK,
                fontsize=VALUE,
                ha="right",
                va="top",
            )
            cv.text(
                x0 + panel_w / 2,
                y_end + 44,
                "Good calibration images n (log scale)",
                VALUE,
                color=INK_2,
                ha="center",
            )
        cv.footer(_footer(cal["meta"], "calibration-size.json"))
        desc = (
            "Two panels for budgets alpha 1 % and 5 %: the exact median and 5 to 95 % band of the "
            "realised false-reject rate of the split-conformal threshold against the number of "
            "good calibration images, on a log axis with marks at n = 30 and n = 99, with EXP-001 "
            "per-category results as points. Below n = 99 no threshold certifies alpha = 1 %; "
            "with n = 30 the smallest certifiable budget is 1/31 = 3.2 %."
        )
        cv.save_svg(out, title, desc)


# --------------------------------------------------------------------------------------
# 4. Trade-off as the threshold moves (EXP-001 record only)
# --------------------------------------------------------------------------------------


def tradeoff_chart(results: Path, out: Path) -> None:
    """Escape against false-reject rate for the best, median and worst category."""
    tr = _load(results, "EXP-001-tradeoff.json")
    cats = tr["categories"]
    med = next(c for c in cats if c["role"] == "median")
    e1 = float(np.mean([p["escape"] for p in med["points"] if p["alpha"] == 0.01])) * 100
    e5 = float(np.mean([p["escape"] for p in med["points"] if p["alpha"] == 0.05])) * 100
    title = (
        f"From α = 5{THIN}% to 1{THIN}%, escapes in the median category rise from "
        f"{e5:.0f} to {e1:.0f}{THIN}%"
    )
    subtitle = [
        "Escape rate against false-reject rate over all thresholds (test split, seed 0) for the "
        "best, median and worst",
        "category by image AUROC. Markers: the conformal operating points of seeds 0–2.",
    ]
    legend = [
        LegendItem("all thresholds, seed 0", INK_2, None, line=True),
        LegendItem(f"conformal τ, α = 1{THIN}%", INK, "o", True),
        LegendItem(f"conformal τ, α = 5{THIN}%", INK, "s", False),
    ]
    panel_w, gap, y_lab = 268, 18, 34
    with house_style():
        top = st.header_height(2, True) + 34
        plot_top = top + 56
        plot_h = 250
        y_end = plot_top + plot_h
        cv = Canvas(st.canvas_height(y_end + 46))
        cv.header(title, subtitle, legend)
        cv.text(PAD, top + 40, "Escape rate (%)", VALUE, color=INK_2)
        for i, c in enumerate(cats):
            x0 = PAD + y_lab + i * (panel_w + gap)
            tx = x0 - y_lab if i == 0 else x0
            cv.text(tx, top, f"{c['role']}: {c['category']}", LABEL, weight=st.BOLD)
            cv.text(tx, top + 18, f"image AUROC {c['image_auroc']:.3f}", VALUE, color=INK_2)
            ax = cv.axes(x0, plot_top, panel_w, plot_h)
            ax.set_xlim(-0.6, 20)
            ax.set_ylim(-2, 104)  # headroom so markers at 0 % and 100 % are not cut
            ax.set_xticks([0, 5, 10, 15, 20])
            ax.set_yticks([0, 25, 50, 75, 100])
            if i:
                ax.set_yticklabels([])
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            ax.plot(
                np.array(c["curve"]["frr"]) * 100,
                np.array(c["curve"]["escape"]) * 100,
                color=INK_2,
                linewidth=2,
                drawstyle="steps-post",
            )
            for alpha, tag in ((0.01, "a01"), (0.05, "a05")):
                marker, filled = ALPHA_STYLE[tag]
                pts = [p for p in c["points"] if p["alpha"] == alpha]
                for p in pts:
                    _dot(ax, p["frr"] * 100, p["escape"] * 100, INK, marker, filled)
            cv.text(
                x0 + panel_w / 2,
                y_end + 38,
                "False-reject rate (%)",
                VALUE,
                color=INK_2,
                ha="center",
            )
        cv.footer(_footer(tr["meta"], "EXP-001-tradeoff.json"))
        desc = (
            "Three panels plot escape rate against false-reject rate over all thresholds for the "
            "best, median and worst VisA category by image AUROC, with the conformal operating "
            f"points at alpha 1 % and 5 % for three seeds. Median category {med['category']}: "
            f"escape rate {e5:.0f} % at alpha 5 % and {e1:.0f} % at alpha 1 %."
        )
        cv.save_svg(out, title, desc)


# --------------------------------------------------------------------------------------
# 5. Latency and INT8 cost (README)
# --------------------------------------------------------------------------------------

PATHS = (
    ("torch", "PyTorch FP32 · GPU (MPS)", GPU, "o", True),
    ("onnx_fp32", "ONNX Runtime FP32 · CPU", FP32, "o", True),
    ("onnx_int8_conv", "ONNX Runtime INT8, conv · CPU", INT8, "s", True),
    ("onnx_int8_all", "ONNX Runtime INT8, all · CPU", INT8, "s", False),
)


def latency_chart(results: Path, out: Path) -> None:
    """Batch-1 latency per runtime and precision; below it, the AUROC change of INT8."""
    e2 = _load(results, "EXP-002.json")
    b10 = _load(results, "EXP-002-bank10.json")["categories"][0]
    ref = next(r for r in e2["categories"] if r["category"] == b10["category"])

    def delta(r: dict[str, Any], key: str) -> float:
        return float(
            r["variants"][key]["accuracy"]["image_auroc"]
            - r["variants"]["onnx_fp32"]["accuracy"]["image_auroc"]
        )

    speed = [
        r["variants"]["onnx_fp32"]["latency"]["p50_ms"]
        / r["variants"]["onnx_int8_conv"]["latency"]["p50_ms"]
        for r in e2["categories"]
    ]
    conv_d = [delta(r, "onnx_int8_conv") for r in e2["categories"]]
    lo_pct, hi_pct = round((min(speed) - 1) * 100), round((max(speed) - 1) * 100)
    loss = (
        "with no AUROC loss"
        if min(conv_d) >= 0
        else (f"losing up to {abs(min(conv_d)) * 100:.1f} AUROC points")
    )
    title = f"INT8 runs {lo_pct}–{hi_pct}{THIN}% faster than FP32 on the CPU {loss}"
    hw = e2["meta"]["hardware"]
    subtitle = [
        f"Batch 1, 256 × 256, {e2['config']['latency_runs']} calls after 10 warm-up: point p50, "
        "whisker to p95. INT8 = convolutions unless “all”.",
        f"Laptop, not edge hardware: {hw.get('cpu_brand', hw['machine'])}, ONNX Runtime "
        f"{e2['meta']['onnxruntime']} (CPU), PyTorch on the GPU (MPS); latency for "
        f"{ref['category']}.",
    ]
    legend = [
        LegendItem(label.split(" · ")[0], color, marker, filled)
        for _, label, color, marker, filled in PATHS
    ]
    groups = [
        (f"1{THIN}% memory bank ({ref['bank_size']:,} patches)", ref),
        (f"10{THIN}% memory bank ({b10['bank_size']:,} patches)", b10),
    ]
    lat_x, lat_w, col = 300, 520, 846
    with house_style():
        top = st.header_height(2, True) + 40
        rows: list[tuple[float, str, dict[str, Any], str, str, bool]] = []
        heads: list[tuple[float, str]] = []
        y = top + 10
        for gi, (head, rec) in enumerate(groups):
            if gi:
                y += 12
            heads.append((y, head))
            y += 24
            for key, label, color, marker, filled in PATHS:
                lat = (
                    rec["torch"]["latency"]
                    if key == "torch"
                    else rec["variants"].get(key, {}).get("latency")
                )
                if lat is None:
                    continue
                rows.append((y, label, lat, color, marker, filled))
                y += ROW
        lat_end = y - ROW + 14
        # Accuracy panel below, with its own header and rows.
        acc_head = lat_end + 19 + 50
        acc_top = acc_head + 22
        cats_ = list(e2["categories"])
        acc_rows = [acc_top + 10 + i * ROW for i in range(len(cats_))]
        acc_end = acc_rows[-1] + 14
        cv = Canvas(st.canvas_height(acc_end + 19))
        cv.header(title, subtitle, legend)
        cv.text(lat_x, top - 20, "Latency per part, batch 1 (ms, log scale)", LABEL)
        cv.text(col, top - 20, "p50 (ms)", VALUE, color=INK_2)
        lat_ticks = [10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
        hi_lat = max(r[2]["p95_ms"] for r in rows)
        lat_ticks = lat_ticks[: next(i for i, t in enumerate(lat_ticks) if t >= hi_lat) + 1]
        lax = cv.axes(lat_x, top - 4, lat_w, lat_end - top + 4)
        lax.set_xscale("log")
        lax.set_xlim(lat_ticks[0] * 0.85, lat_ticks[-1] * 1.05)
        lax.set_ylim(lat_end, top - 4)
        lax.set_yticks([])
        lax.set_xticks(lat_ticks)
        lax.set_xticklabels([f"{t:g}" for t in lat_ticks])
        lax.minorticks_off()
        lax.xaxis.grid(True)
        lax.set_axisbelow(True)
        for gy, head in heads:
            cv.text(PAD, gy + 5, head, LABEL, weight=st.BOLD)
        for ry, label, lat, color, marker, filled in rows:
            cv.text(PAD + 12, ry + 5, label, LABEL)
            nan = float("nan")
            lax.plot(
                [lat["p50_ms"], lat["p95_ms"], nan, lat["p95_ms"], lat["p95_ms"]],
                [ry, ry, nan, ry - 3, ry + 3],
                color=color,
                linewidth=2,
                clip_on=False,
            )
            _dot(lax, lat["p50_ms"], ry, color, marker, filled)
            cv.text(col, ry + 5, f"{lat['p50_ms']:.0f}", VALUE, color=INK_2)
        # Accuracy change against ONNX Runtime FP32.
        cv.text(PAD, acc_head, "Change in image AUROC vs ONNX FP32 (points)", LABEL, weight=st.BOLD)
        cv.text(
            PAD, acc_head + 18, f"Seed 0, 1{THIN}% memory bank, threshold-free.", VALUE, color=INK_2
        )
        dax = cv.axes(lat_x, acc_top - 4, lat_w, acc_end - acc_top + 4)
        all_d = [
            delta(r, k) * 100
            for r in cats_
            for k in ("onnx_int8_conv", "onnx_int8_all")
            if k in r["variants"]
        ]
        lim = max(1.0, max(abs(d) for d in all_d) * 1.1)
        dticks = nice_ticks(-lim, lim, 4)
        dax.set_xlim(dticks[0], dticks[-1])
        dax.set_ylim(acc_end, acc_top - 4)
        dax.set_yticks([])
        dax.set_xticks(dticks)
        dax.set_xticklabels([st.signed(t, 0) if t else "0" for t in dticks])
        dax.xaxis.grid(True)
        dax.set_axisbelow(True)
        dax.axvline(0, color=INK_2, linewidth=1)
        zero_px = lat_x + lat_w * (0 - dticks[0]) / (dticks[-1] - dticks[0])
        cv.text(zero_px + 4, acc_top - 6, "no difference", VALUE, color=INK_2)
        for r, ry in zip(cats_, acc_rows, strict=True):
            cv.text(PAD + 12, ry + 5, r["category"], LABEL)
            vals = []
            for key, _label, color, marker, filled in PATHS[2:]:
                if key not in r["variants"]:
                    continue
                d = delta(r, key) * 100
                vals.append(f"{st.signed(d, 1)}")
                _dot(dax, d, ry + (-5 if key == "onnx_int8_conv" else 5), color, marker, filled)
            cv.text(col, ry + 5, " / ".join(vals), VALUE, color=INK_2)
        cv.text(col, acc_top - 6, "conv / all", VALUE, color=INK_2)
        cv.footer(_footer(e2["meta"], "EXP-002.json", "EXP-002-bank10.json"))
        desc = (
            "Dot plot of batch-1 latency per part (p50 with whisker to p95, log axis) for "
            "PyTorch FP32 on the GPU and ONNX Runtime FP32 and INT8 on the CPU, for a 1 % and a "
            "10 % memory bank. Below, a dot plot of the change in image AUROC of the two INT8 "
            "variants against ONNX FP32 per category, with a zero line. INT8 convolutions are "
            f"{lo_pct} to {hi_pct} % faster than FP32. Laptop, not edge hardware."
        )
        cv.save_svg(out, title, desc)


# --------------------------------------------------------------------------------------
# 6. Failure cases (README, raster)
# --------------------------------------------------------------------------------------

_BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _tile(img: Image.Image, size: int) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def _desaturate(rgb: np.ndarray) -> np.ndarray:
    grey = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    light = 0.55 * grey + 0.45 * 255  # lift towards white so the map reads on top
    return np.repeat(light[..., None], 3, axis=2).astype(np.uint8)


def failure_composite(results: Path, out: Path) -> None:
    """Six failure cases, 3 rows x 2 cases: input with the true defect | map over the part."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    case_dir = results / "EXP-001" / "cases"
    manifest = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    escapes = [c for c in cases if c["kind"] == "escape"]
    rejects = [c for c in cases if c["kind"] == "false-reject"]
    ordered = [c for pair in zip(escapes, rejects, strict=False) for c in pair]
    ordered += [c for c in cases if c not in ordered]
    ordered = ordered[:6]
    tile, inner, gutter, cap_h = 214, 8, 24, 44
    width = WIDTH
    head_h = 96
    n_rows = (len(ordered) + 1) // 2
    bar_h = 96
    height = PAD + head_h + n_rows * (tile + cap_h) + (n_rows - 1) * 16 + bar_h + PAD
    ramp = LinearSegmentedColormap.from_list("ramp", _BLUE_RAMP)
    dpi = 100
    pt = 72 / dpi  # points per pixel at this dpi
    with house_style():
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)

        def box(x: float, y: float, w: float, h: float) -> Any:
            ax = fig.add_axes((x / width, 1 - (y + h) / height, w / width, h / height))
            ax.set_axis_off()
            return ax

        def outline(ax: Any, m: np.ndarray, px: float) -> None:
            ax.contour(m, levels=[0.5], colors=[INK], linewidths=(px + 2.2) * pt * 1.39)
            ax.contour(m, levels=[0.5], colors=[ESCAPE], linewidths=px * pt * 1.39)

        def text(x: float, y: float, s: str, size: int, **kw: Any) -> None:
            fig.text(x / width, 1 - y / height, s, fontsize=size * pt, va="baseline", **kw)

        text(
            PAD,
            PAD + 16,
            "Where the baseline fails at α = 1 %: three missed defects, three good parts rejected",
            20,
            weight=st.BOLD,
            color=INK,
        )
        text(
            PAD,
            PAD + 42,
            "Left: the part with the true defect outlined. Right: the same part "
            "with the anomaly map overlaid (transparent below 0.5 τ)",
            14,
            color=INK_2,
        )
        text(
            PAD,
            PAD + 62,
            "and the contour where the map crosses the threshold τ. EXP-001, "
            "seed 0; images 256 × 256.",
            14,
            color=INK_2,
        )
        for i, c in enumerate(ordered):
            row, col = divmod(i, 2)
            x0 = PAD + col * (2 * tile + inner + gutter)
            y0 = PAD + head_h + row * (tile + cap_h + 16)
            image = Image.open(case_dir / f"{c['case']}_image.png")
            mask_img = Image.open(case_dir / f"{c['case']}_mask.png")
            map_img = Image.open(case_dir / f"{c['case']}_map.png")
            rgb = _tile(image, tile)
            mask = np.asarray(mask_img.resize((tile, tile), Image.Resampling.NEAREST)) > 127
            rel = np.asarray(map_img.resize((tile, tile), Image.Resampling.BILINEAR)) / 100.0
            left = box(x0, y0, tile, tile)
            left.imshow(rgb, interpolation="nearest")
            if mask.any():  # dark halo under the orange line: readable on any part colour
                outline(left, mask, 2.4)
            right = box(x0 + tile + inner, y0, tile, tile)
            right.imshow(_desaturate(rgb), interpolation="nearest")
            colours = ramp(np.clip(rel / 2.0, 0, 1))
            colours[..., 3] = np.clip((rel - 0.5) / 0.5, 0, 1) * 0.9
            right.imshow(colours, interpolation="nearest")
            if mask.any():  # the true defect, thin and dashed: shows where the map should light up
                right.contour(
                    mask,
                    levels=[0.5],
                    colors=[ESCAPE],
                    linewidths=1.4 * pt * 1.39,
                    linestyles="dashed",
                )
            if rel.max() >= 1.0:
                right.contour(rel, levels=[1.0], colors=[INK], linewidths=2.4 * pt * 1.39)
            area = mask.mean()
            if mask.any() and area < 0.015:
                ys_, xs_ = np.nonzero(np.asarray(mask_img) > 127)
                cy, cx = int(ys_.mean()), int(xs_.mean())
                half = 24
                cy, cx = min(max(cy, half), 256 - half), min(max(cx, half), 256 - half)
                crop_rgb = np.asarray(image.convert("RGB"))[
                    cy - half : cy + half, cx - half : cx + half
                ]
                crop_mask = (np.asarray(mask_img) > 127)[
                    cy - half : cy + half, cx - half : cx + half
                ]
                inset_px = 96
                ins = box(x0 + tile - inset_px - 4, y0 + 4, inset_px, inset_px)
                ins.imshow(crop_rgb, interpolation="nearest")
                if crop_mask.any():
                    outline(ins, crop_mask, 2.0)
                ins.add_patch(
                    Rectangle(
                        (-0.5, -0.5),
                        2 * half,
                        2 * half,
                        fill=False,
                        edgecolor=SURFACE,
                        linewidth=2.0,
                    )
                )
                text(
                    x0 + tile - inset_px - 4 + 6,
                    y0 + 4 + 16,
                    "2×",
                    12,
                    color=SURFACE,
                    weight=st.BOLD,
                )
            verdict = "missed defect" if c["kind"] == "escape" else "good part rejected"
            rel_sign = "≤" if c["kind"] == "escape" else ">"
            text(x0, y0 + tile + 18, f"{c['category']} · {verdict}", 13, color=INK)
            text(
                x0,
                y0 + tile + 36,
                f"score {c['score']:.2f} {rel_sign} τ {c['tau']:.2f}",
                12,
                color=INK_2,
            )
        by = height - PAD - bar_h + 40
        text(PAD, by, "anomaly score ÷ τ", 13, color=INK)
        cbar = box(PAD + 150, by - 12, 240, 12)
        grad = ramp(np.linspace(0, 1, 256))[None, :, :].copy()
        grad[..., 3] = np.clip((np.linspace(0, 2, 256) - 0.5) / 0.5, 0, 1)[None, :] * 0.9
        cbar.imshow(np.full((1, 256, 3), 0.85), aspect="auto")
        cbar.imshow(grad, aspect="auto")
        for frac, lab in ((0.0, "0"), (0.25, "0.5"), (0.5, "1 = τ"), (1.0, "2")):
            text(PAD + 150 + 240 * frac, by + 14, lab, 12, color=INK_2, ha="center")
        text(
            PAD,
            height - PAD + 2,
            "Images: VisA (Zou et al., ECCV 2022), CC BY 4.0; resized to "
            "256 × 256, outlined and overlaid. Source: results/EXP-001/cases/ · code "
            f"{str(manifest['meta']['git_sha'])[:7]}",
            12,
            color=INK_2,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor=SURFACE, metadata={"Software": None})
        plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as img:
        rgb_img = img.convert("RGB")
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb_img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        out, optimize=True
    )


def _student_chart(results: Path, out: Path) -> None:
    from gutteil.charts_distill import student_chart  # noqa: PLC0415  # imports this module

    student_chart(results, out)


CHARTS: tuple[Chart, ...] = (
    Chart("results-gate.svg", ("EXP-005.json",), gate_chart),
    Chart("results-exp001.svg", ("EXP-001.json", "EXP-001-exchangeability.json"), hero_chart),
    Chart("results-exp001-vs-published.svg", ("literature.json",), published_chart),
    Chart("calibration-size.svg", ("calibration-size.json",), calibration_chart),
    Chart("results-exp001-tradeoff.svg", ("EXP-001-tradeoff.json",), tradeoff_chart),
    Chart("results-exp002-latency.svg", ("EXP-002.json", "EXP-002-bank10.json"), latency_chart),
    Chart("failure-cases.png", ("EXP-001/cases/manifest.json",), failure_composite),
    Chart("results-exp009-student.svg", ("EXP-009.json", "EXP-009-latency.json"), _student_chart),
)


def render_all(results: Path, assets: Path) -> list[Path]:
    """Render every chart whose sources exist; returns the files written."""
    written = []
    for chart in CHARTS:
        if all((results / s).exists() for s in chart.sources):
            out = assets / chart.name
            chart.render(results, out)
            written.append(out)
    return written


def _same(a: Path, b: Path) -> bool:
    if a.suffix == ".png":
        with Image.open(a) as ia, Image.open(b) as ib:
            if ia.size != ib.size:
                return False
            xa = np.asarray(ia.convert("RGB"), dtype=np.int16)
            xb = np.asarray(ib.convert("RGB"), dtype=np.int16)
            return bool(np.abs(xa - xb).mean() < 1.0)
    return a.read_bytes() == b.read_bytes()


def check_fresh(results: Path, assets: Path, scratch: Path) -> list[str]:
    """Re-render into ``scratch``; list committed charts that are missing or differ."""
    stale = []
    for path in render_all(results, scratch):
        committed = assets / path.name
        if not committed.exists() or not _same(path, committed):
            stale.append(path.name)
    return stale
