"""EXP-009 chart: escape rate of the distilled student against PatchCore, image by image.

Kept apart from ``gutteil.charts`` (which registers it) because it belongs to the distillation
track; it uses the same house style, helpers and checks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gutteil import style as st
from gutteil.charts import ROW, _dot, _footer, _load, _row_frame, _rule, _whisker, _xlim
from gutteil.style import (
    ESCAPE,
    INK,
    INK_2,
    LABEL,
    PAD,
    THIN,
    VALUE,
    WIDTH,
    Canvas,
    LegendItem,
    house_style,
    nice_ticks,
)

LATENCY_FILE = "EXP-009-latency.json"


def _pts(iv: dict[str, Any], digits: int) -> str:
    def f(x: float) -> str:
        v = round(x * 100, digits)
        return f"{0:.{digits}f}" if v == 0 else st.signed(v, digits)

    return f"{f(iv['estimate'])} [{f(iv['ci_low'])}, {f(iv['ci_high'])}]"


def _ms(x: float) -> str:
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}"


def _title(student: float, base: float, diff: dict[str, Any]) -> str:
    s, b = f"{student * 100:.0f}{THIN}%", f"{base * 100:.0f}{THIN}%"
    if diff["ci_low"] > 0:
        return f"The distilled student misses more defects than PatchCore: {s} vs {b}"
    if diff["ci_high"] < 0:
        return f"The distilled student misses fewer defects than PatchCore: {s} vs {b}"
    return f"The distilled student matches PatchCore on escapes: {s} vs {b}"


def student_chart(results: Path, out: Path) -> None:
    """Escape at alpha 1 % per category (dumbbell) and the paired difference (forest plot)."""
    data = _load(results, "EXP-009.json")
    latency = _load(results, LATENCY_FILE) if (results / LATENCY_FILE).exists() else None
    tag = "alpha_a01"
    primary = data["config"]["primary_variant"]
    paired = data["paired_vs_patchcore"][primary]
    base_name = paired["baseline"]
    roi = primary.endswith("_roi")
    stud = {c["category"]: c for c in data["variants"][primary]["categories"]}
    base = {c["category"]: c for c in data["variants"][base_name]["categories"]}
    cats = sorted(stud, key=lambda c: -stud[c][tag]["escape"]["estimate"])
    s_ov = data["variants"][primary]["overall"][tag]
    b_ov = data["variants"][base_name]["overall"][tag]
    d_ov = paired[tag]["escape_diff_micro"]
    seeds = data["variants"][primary]["seeds"]
    seed_txt = f"seeds {seeds[0]}–{seeds[-1]}" if len(seeds) > 1 else f"seed {seeds[0]}"
    n_bad = s_ov["escape_micro"]["n"]
    title = _title(s_ov["escape_micro"]["estimate"], b_ov["escape_micro"]["estimate"], d_ov)
    n_def = {stud[c]["n_test_defective"] for c in cats}
    per_cat = (
        f", {n_def.pop()} defective images per category"
        if len(n_def) == 1
        else f", {n_bad:,} defective images"
    )
    subtitle = [
        f"{'Both models with the part-region ROI' if roi else 'Same test images'}: "
        f"{len(cats)} VisA categor{'y' if len(cats) == 1 else 'ies'} × {seed_txt}{per_cat}.",
        f"Left: seed means. Right: paired difference, 95{THIN}% image cluster-bootstrap CI, "
        "hidden if narrower than the point.",
    ]
    legend = [
        LegendItem(
            "PatchCore WRN-50 (EXP-004)" if roi else "PatchCore WRN-50 (EXP-001)",
            ESCAPE,
            "o",
            False,
        ),
        LegendItem("distilled student, 3.4 M parameters", ESCAPE, "o", True),
        LegendItem("pooled difference", ESCAPE, "D", True),
    ]
    rows: list[dict[str, Any]] = [
        {
            "label": c,
            "s": stud[c][tag]["escape"]["estimate"],
            "b": base[c][tag]["escape"]["estimate"],
            "d": paired["per_category"][c][tag]["escape_diff"],
            "bold": False,
        }
        for c in cats
    ]
    rows.append(
        {
            "label": f"all, pooled ({n_bad:,})",
            "s": s_ov["escape_micro"]["estimate"],
            "b": b_ov["escape_micro"]["estimate"],
            "d": d_ov,
            "bold": True,
        }
    )
    notes: list[str] = []
    if latency is not None:
        ratio = latency["gate_coreset_ratio"]

        def p50(kind: str, r: float) -> str:
            g = latency["graphs"][f"{kind}-{r}"]["variants"]["onnx_fp32"]["latency"]
            return _ms(g["p50_ms"])

        head = (
            f"Per part, {latency['config']['category']}, laptop CPU, ONNX Runtime FP32, batch 1, "
            f"p50: student {p50('student', ratio)} ms vs PatchCore {p50('patchcore', ratio)} ms"
        )
        tail = f"with the {ratio * 100:g}{THIN}% memory bank evaluated here"
        small = sorted(
            g["coreset_ratio"] for g in latency["graphs"].values() if g["coreset_ratio"] < ratio
        )
        if small:
            r = small[0]
            tail += (
                f"; {p50('student', r)} ms vs {p50('patchcore', r)} ms with the "
                f"{r * 100:g}{THIN}% bank used in the packages (EXP-008)"
            )
        notes = [head, tail + "."]
    x_name = PAD
    esc_x, esc_w = 214, 270
    d_x, d_w = 520, 250
    col = 790
    with house_style():
        top = st.header_height(2, True) + 40
        ys = [top + 10 + i * ROW for i in range(len(rows) - 1)]
        ys.append(ys[-1] + ROW + 16)
        y_end = ys[-1] + 14
        y_arrows = y_end + 19 + 22
        y_note = y_arrows + 30
        y_last = y_note + 18 * (len(notes) - 1) if notes else y_arrows
        cv = Canvas(st.canvas_height(y_last))
        cv.header(title, subtitle, legend)
        hy = top - 20
        cv.text(esc_x, hy, f"Escape rate (%), α = 1{THIN}%", LABEL, color=INK)
        cv.text(d_x, hy, "Student − PatchCore (points)", LABEL, color=INK)
        cv.text(col, hy, f"difference [95{THIN}% CI]", VALUE, color=INK_2)
        esc_ticks = [0.0, 25.0, 50.0, 75.0, 100.0]
        eax = cv.axes(esc_x, top - 4, esc_w, y_end - top + 4)
        _row_frame(eax, esc_ticks, top - 4, y_end)
        st.value_axis(eax, esc_ticks, [f"{t:g}" for t in esc_ticks])
        lows = [min(0.0, r["d"]["ci_low"] * 100) for r in rows]
        highs = [max(0.0, r["d"]["ci_high"] * 100) for r in rows]
        d_ticks = nice_ticks(min(-10.0, *lows), max(10.0, *highs), 5)
        dax = cv.axes(d_x, top - 4, d_w, y_end - top + 4)
        _row_frame(dax, d_ticks, top - 4, y_end)
        st.value_axis(dax, d_ticks, [st.signed(t, 0) if t else "0" for t in d_ticks])
        dax.axvline(0, color=INK_2, linewidth=1, zorder=1)
        lo, hi = _xlim(d_ticks)
        ppu = d_w / (hi - lo)
        zero_px = d_x + d_w * (0 - lo) / (hi - lo)
        cv.text(zero_px + 4, top - 3, "no difference", VALUE, color=INK_2)
        for row, y in zip(rows, ys, strict=True):
            weight: int | str = st.BOLD if row["bold"] else "normal"
            cv.text(x_name, y + 5, row["label"], LABEL, weight=weight)
            sx, bx = row["s"] * 100, row["b"] * 100
            eax.plot([bx, sx], [y, y], color=st.RULE, linewidth=2, zorder=2)
            _dot(eax, bx, y, ESCAPE, "o", False)
            _dot(eax, sx, y, ESCAPE, "o", True)
            d = row["d"]
            _whisker(dax, d["ci_low"] * 100, d["ci_high"] * 100, y, ESCAPE, ppu)
            _dot(dax, d["estimate"] * 100, y, ESCAPE, "D" if row["bold"] else "o", True)
            cv.text(
                col,
                y + 5,
                _pts(d, 1 if row["bold"] else 0),
                VALUE,
                weight=weight,
                color=INK if row["bold"] else INK_2,
            )
        _rule(cv, x_name, WIDTH - PAD, ys[-1] - ROW / 2 - 8)
        cv.text(zero_px - 6, y_arrows, "← student misses fewer", VALUE, color=INK_2, ha="right")
        cv.text(zero_px + 6, y_arrows, "student misses more →", VALUE, color=INK_2)
        for i, line in enumerate(notes):
            cv.text(PAD, y_note + 18 * i, line, VALUE, color=INK_2)
        sources = ["EXP-009.json"] + ([LATENCY_FILE] if latency is not None else [])
        cv.footer(_footer(data["meta"], *sources))
        desc = (
            "Two panels, one row per VisA category sorted by the student's escape rate at alpha "
            "1 %, then the pooled result. Left: escape rate of PatchCore (hollow circle) and of "
            "the distilled student (filled circle), joined by a line. Right: paired difference "
            "student minus PatchCore in points with 95 % cluster-bootstrap intervals and a zero "
            f"line. Pooled: student {s_ov['escape_micro']['estimate'] * 100:.1f} %, PatchCore "
            f"{b_ov['escape_micro']['estimate'] * 100:.1f} %, difference {_pts(d_ov, 1)} points."
            + (" " + " ".join(notes) if notes else "")
        )
        cv.save_svg(out, title, desc)
