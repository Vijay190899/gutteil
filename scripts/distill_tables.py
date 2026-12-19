"""Print the EXP-009 tables (training, decisions, paired differences, gate, latency) as markdown.

The numbers in the EXP-009 record and the model card are pasted from this output, never typed:

    uv run python scripts/distill_tables.py results/EXP-009.json results/EXP-009-latency.json

The latency file is optional.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

NAMES = {
    "student_knn_roi": "Student + ROI, kNN (primary)",
    "patchcore_roi_exp004": "PatchCore WRN-50 + ROI (EXP-004)",
    "student_knn": "Student, kNN, no ROI",
    "patchcore_exp001": "PatchCore WRN-50, no ROI (EXP-001)",
    "student_teacher_gap": "Student–teacher gap, no ROI",
    "teacher_knn": "DINOv2 teacher, kNN, no ROI",
}


def pct(iv: dict[str, Any], digits: int = 1) -> str:
    """'12.3 % [9.8, 15.0]' from an interval of fractions."""
    e, lo, hi = (iv[k] * 100 for k in ("estimate", "ci_low", "ci_high"))
    return f"{e:.{digits}f} % [{lo:.{digits}f}, {hi:.{digits}f}]"


def pts(iv: dict[str, Any], digits: int = 1) -> str:
    """Signed difference in points: '+3.2 [−1.0, +7.5]' (fractions in, points out)."""

    def f(x: float) -> str:
        v = round(x * 100, digits)
        return f"{0:.{digits}f}" if v == 0 else f"{v:+.{digits}f}".replace("-", "−")

    return f"{f(iv['estimate'])} [{f(iv['ci_low'])}, {f(iv['ci_high'])}]"


def auc(iv: dict[str, Any]) -> str:
    """'0.952 [0.931, 0.970]'."""
    return f"{iv['estimate']:.3f} [{iv['ci_low']:.3f}, {iv['ci_high']:.3f}]"


def budgets(data: dict[str, Any]) -> list[tuple[str, str]]:
    """(result key tag, label) for each budget, e.g. ('a01', 'α = 1 %')."""
    return [(f"a{round(a * 100):02d}", f"α = {a * 100:g} %") for a in data["config"]["alphas"]]


def training(data: dict[str, Any]) -> None:
    print("### Training (one process, Apple MPS)\n")
    print(
        "| Seed | Training / held-out fit images | Epochs (steps) | Distillation loss, train | "
        "Distillation loss, held-out fit images | Images/s (median epoch) | Time (awake) |"
    )
    print("|---|---|---|---|---|---|---|")
    for seed, t in sorted(data["training"].items()):
        if not t.get("history"):
            print(f"| {seed} | no training summary in the results file | | | | | |")
            continue
        rate = statistics.median(h["images_per_s"] for h in t["history"])
        print(
            f"| {seed} | {t['n_train']:,} / {t['n_val']:,} | {t['epochs_run']} ({t['steps']:,}) | "
            f"{t['final_train_loss']:.3f} | {t['final_val_loss']:.3f} | {rate:.0f} | "
            f"{t['wall_time_s'] / 60:.0f} min |"
        )
    print()


def decisions(data: dict[str, Any]) -> None:
    v = data["variants"]
    (t1, l1), (t2, l2) = budgets(data)[:2]
    print("### Decision rates and literature metrics, all categories\n")
    print(
        f"| Score | Seeds | FRR {l1} | Escape {l1} | FRR {l2} | Escape {l2} | "
        "Image AUROC (mean) | AU-PRO (mean) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for key, name in NAMES.items():
        if key not in v:
            continue
        ov = v[key]["overall"]
        a1, a5 = ov[f"alpha_{t1}"], ov[f"alpha_{t2}"]
        seeds = ", ".join(str(s) for s in v[key]["seeds"])
        print(
            f"| {name} | {seeds} | {pct(a1['frr_micro'])} | {pct(a1['escape_micro'])} | "
            f"{pct(a5['frr_micro'])} | {pct(a5['escape_micro'])} | "
            f"{auc(ov['image_auroc_mean'])} | {ov['au_pro_mean']['mean']:.3f} |"
        )
    primary = data["config"]["primary_variant"]
    n_good = v[primary]["overall"][f"alpha_{t1}"]["frr_micro"]["n"]
    n_bad = v[primary]["overall"][f"alpha_{t1}"]["escape_micro"]["n"]
    print(f"\nPooled over {n_good} good and {n_bad} defective test images.\n")


def paired(data: dict[str, Any]) -> None:
    (t1, l1), (t2, l2) = budgets(data)[:2]
    print("### Paired differences against PatchCore on the same images and seeds (points)\n")
    print(
        f"| Score | Against | Baseline seeds | Δ escape {l1} | Δ FRR {l1} | Δ escape {l2} | "
        f"Δ FRR {l2} | Δ image AUROC (mean) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for key, p in data["paired_vs_patchcore"].items():
        a1, a5 = p[f"alpha_{t1}"], p[f"alpha_{t2}"]
        seeds = ", ".join(str(s) for s in p["baseline_seeds"])
        print(
            f"| {NAMES[key]} | {NAMES[p['baseline']]} | {seeds} | {pts(a1['escape_diff_micro'])} | "
            f"{pts(a1['frr_diff_micro'])} | {pts(a5['escape_diff_micro'])} | "
            f"{pts(a5['frr_diff_micro'])} | {pts(p['image_auroc_mean_diff'])} |"
        )
    print()


def per_category(data: dict[str, Any]) -> None:
    (t1, l1), (t2, l2) = budgets(data)[:2]
    primary = data["config"]["primary_variant"]
    base = data["paired_vs_patchcore"][primary]["baseline"]
    s = {c["category"]: c for c in data["variants"][primary]["categories"]}
    b = {c["category"]: c for c in data["variants"][base]["categories"]}
    p = data["paired_vs_patchcore"][primary]["per_category"]
    order = sorted(s, key=lambda c: -s[c][f"alpha_{t1}"]["escape"]["estimate"])

    def r(iv: dict[str, Any]) -> str:
        e, lo, hi = (round(iv[k] * 100) for k in ("estimate", "ci_low", "ci_high"))
        return f"{e} % [{lo}, {hi}]"

    print(f"### Per category, {NAMES[primary]} against {NAMES[base]}, worst escape first\n")
    print(
        f"| Category | n good / defective | Student FRR {l1} | Student escape {l1} | "
        f"PatchCore escape {l1} | Δ escape {l1} (points) | Student escape {l2} | "
        "Image AUROC student / PatchCore | AU-PRO student / PatchCore |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for c in order:
        sc, bc = s[c], b[c]
        print(
            f"| {c} | {sc['n_test_good']} / {sc['n_test_defective']} | "
            f"{r(sc[f'alpha_{t1}']['frr'])} | {r(sc[f'alpha_{t1}']['escape'])} | "
            f"{r(bc[f'alpha_{t1}']['escape'])} | {pts(p[c][f'alpha_{t1}']['escape_diff'], 0)} | "
            f"{r(sc[f'alpha_{t2}']['escape'])} | "
            f"{sc['image_auroc']['estimate']:.3f} / {bc['image_auroc']['estimate']:.3f} | "
            f"{sc['au_pro']['mean']:.3f} / {bc['au_pro']['mean']:.3f} |"
        )
    print()


def gate(data: dict[str, Any]) -> None:
    for key in ("gate", "gate_no_roi"):
        if key == "gate_no_roi" and data.get("gate_no_roi") == data["gate"]:
            continue
        _gate(data[key])


def _gate(g: dict[str, Any]) -> None:
    ch = g["checks"]
    print(f"### Stage-1 gate at α = {g['alpha'] * 100:g} %: passed = {g['passed']}\n")
    if g.get("comparison"):
        print(f"{g['comparison']}.\n")
    print("| Check | Measured | Criterion | Passed |")
    print("|---|---|---|---|")
    e = ch["escape"]
    print(
        f"| Escape, pooled | {e['student'] * 100:.1f} % | ≤ {e['limit'] * 100:.1f} % "
        f"(upper end of the baseline's interval) | {e['passed']} |"
    )
    f = ch["frr"]
    print(
        f"| FRR interval, pooled | lower end {f['student_ci_low'] * 100:.1f} % | "
        f"≤ {f['alpha'] * 100:g} % | {f['passed']} |"
    )
    lat = ch["latency"]
    if lat.get("passed") is None:
        print("| Latency | not measured | — | — |")
    else:
        print(
            f"| ONNX FP32 p50, {lat['coreset_ratio'] * 100:g} % bank | student "
            f"{lat['student_p50_ms']:.1f} ms, PatchCore {lat['patchcore_p50_ms']:.1f} ms | "
            f"student < PatchCore | {lat['passed']} |"
        )
    print()


def latency(lat: dict[str, Any]) -> None:
    meta = lat["meta"]
    print(
        f"<!-- latency: git {meta['git_sha'][:7]}, {lat['config']['category']} seed "
        f"{lat['config']['seed']}, ORT {meta['onnxruntime']} -->\n"
    )
    print("### Latency on the laptop CPU (ONNX Runtime, batch 1)\n")
    print(
        "| Graph | Bank (patches × dim) | Precision | File (MB) | p50 (ms) | p95 (ms) | "
        "Image AUROC | FRR α = 5 % | Escape α = 5 % | Rank corr. vs FP32 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g in lat["graphs"].values():
        name = "Student" if g["embedder"] == "student" else "PatchCore WRN-50"
        bank = f"{g['bank_size']:,} × {g['feature_dim']} ({g['coreset_ratio'] * 100:g} %)"
        for vname, v in g["variants"].items():
            acc = v["accuracy"]
            prec = "FP32" if vname == "onnx_fp32" else "INT8 (conv)"
            print(
                f"| {name} | {bank} | {prec} | {v['file_mb']:.1f} | "
                f"{v['latency']['p50_ms']:.1f} | {v['latency']['p95_ms']:.1f} | "
                f"{acc['image_auroc']:.3f} | {acc['frr_a05'] * 100:.0f} % | "
                f"{acc['escape_a05'] * 100:.0f} % | {v['score_rank_corr_vs_fp32']:.3f} |"
            )
    t = lat["teacher"]
    print(
        f"\nTeacher alone ({t['id']}, {t['image_size']} px, FP32): p50 "
        f"{t['latency']['p50_ms']:.1f} ms, p95 {t['latency']['p95_ms']:.1f} ms, "
        f"{t['file_mb']:.1f} MB.\n"
    )


def main(argv: list[str]) -> int:
    data = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    meta = data["meta"]
    print(
        f"<!-- {meta['experiment']} git {meta['git_sha'][:7]}, data "
        f"{(meta['data_fingerprint'] or {}).get('combined')}, seeds {meta['seeds']}, "
        f"{meta['wall_time_s'] / 60:.0f} min awake, peak RSS {meta['peak_rss_mb'] / 1024:.1f} GB -->\n"
    )
    training(data)
    decisions(data)
    paired(data)
    per_category(data)
    gate(data)
    if len(argv) > 2:
        latency(json.loads(Path(argv[2]).read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
