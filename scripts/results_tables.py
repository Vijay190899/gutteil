"""Print the markdown tables used in the README and experiment records from results JSON.

Numbers in the docs are pasted from this script's output, never typed by hand:

    uv run python scripts/results_tables.py results/EXP-001.json
    uv run python scripts/results_tables.py results/EXP-002.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def pct(iv: dict[str, Any], digits: int = 1) -> str:
    """'12.3 % [9.8, 15.0]' from an interval dict holding fractions."""
    e, lo, hi = (iv[k] * 100 for k in ("estimate", "ci_low", "ci_high"))
    return f"{e:.{digits}f} % [{lo:.{digits}f}, {hi:.{digits}f}]"


def auc(iv: dict[str, Any]) -> str:
    """'0.952 [0.931, 0.970]' from an AUROC interval."""
    return f"{iv['estimate']:.3f} [{iv['ci_low']:.3f}, {iv['ci_high']:.3f}]"


def ms(x: dict[str, Any]) -> str:
    """Mean ± sd of a seed-level metric."""
    return f"{x['mean']:.3f} ± {x['sd']:.3f}"


def exp001(data: dict[str, Any]) -> None:
    meta = data["meta"]
    print(
        f"<!-- {meta['experiment']} git {meta['git_sha'][:7]}, data "
        f"{meta['data_fingerprint']['combined']}, seeds {meta['seeds']}, "
        f"{meta['wall_time_s'] / 60:.0f} min, peak RSS {meta['peak_rss_mb'] / 1024:.1f} GB -->\n"
    )
    ov = data["overall"]
    print("### Headline: decision rates at the calibrated threshold (all 12 categories)\n")
    print(
        "| Budget α | FRR, pooled (n good) | Escape, pooled (n defective) | FRR, mean of categories | Escape, mean of categories |"
    )
    print("|---|---|---|---|---|")
    for tag in ("a01", "a05"):
        a = ov[f"alpha_{tag}"]
        print(
            f"| {a['alpha'] * 100:g} % | {pct(a['frr_micro'])} ({a['frr_micro']['n']}) | "
            f"{pct(a['escape_micro'])} ({a['escape_micro']['n']}) | {pct(a['frr_macro'])} | "
            f"{pct(a['escape_macro'])} |"
        )
    print()
    print("### Literature metrics (macro mean over categories)\n")
    print("| Image AUROC [95 % CI] | Pixel AUROC | Pixel AP | AU-PRO (30 % FPR) |")
    print("|---|---|---|---|")
    print(
        f"| {auc(ov['image_auroc_mean'])} | {ov['pixel_auroc_mean']['mean']:.3f} | "
        f"{ov['pixel_ap_mean']['mean']:.3f} | {ov['au_pro_mean']['mean']:.3f} |"
    )
    print()
    cats = sorted(
        data["categories"], key=lambda c: c["alpha_a01"]["escape"]["estimate"], reverse=True
    )
    print("### Per category, worst escape rate at α = 1 % first\n")
    print(
        "| Category | n fit / cal / test good / test defective | FRR α=1 % | Escape α=1 % | "
        "FRR α=5 % | Escape α=5 % | Image AUROC | AU-PRO |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for c in cats:
        print(
            f"| {c['category']} | {c['n_fit']} / {c['n_cal']} / {c['n_test_good']} / "
            f"{c['n_test_defective']} | {pct(c['alpha_a01']['frr'], 0)} | "
            f"{pct(c['alpha_a01']['escape'], 0)} | {pct(c['alpha_a05']['frr'], 0)} | "
            f"{pct(c['alpha_a05']['escape'], 0)} | {auc(c['image_auroc'])} | {ms(c['au_pro'])} |"
        )
    print()
    print("### Threshold spread over seeds\n")
    print("| Category | τ at α=1 % (seeds) | τ at α=5 % (seeds) | Bank size |")
    print("|---|---|---|---|")
    for c in cats:
        t1 = ", ".join(f"{t:.3f}" for t in c["alpha_a01"]["thresholds"])
        t5 = ", ".join(f"{t:.3f}" for t in c["alpha_a05"]["thresholds"])
        print(f"| {c['category']} | {t1} | {t5} | {c['bank_size']['mean']:.0f} |")
    print()
    print("### Pixel metrics per category (mean ± sd over seeds)\n")
    print("| Category | Pixel AUROC | Pixel AP | AU-PRO |")
    print("|---|---|---|---|")
    for c in sorted(data["categories"], key=lambda c: c["category"]):
        print(
            f"| {c['category']} | {ms(c['pixel_auroc'])} | {ms(c['pixel_ap'])} | {ms(c['au_pro'])} |"
        )
    print()
    runs = [r["mlflow_run_id"] for r in data["per_seed"]]
    print(f"MLflow runs: {len(runs)}; first {runs[0]}, last {runs[-1]}")


def exp002(data: dict[str, Any]) -> None:
    meta = data["meta"]
    cfg = data["config"]
    print(
        f"<!-- {meta['experiment']} git {meta['git_sha'][:7]}, coreset {cfg['coreset_ratio']}, "
        f"{meta['wall_time_s'] / 60:.0f} min -->\n"
    )
    print(
        "| Category | Bank | Path | File MB | p50 ms | p95 ms | Image AUROC | AU-PRO | FRR α=1 % | Escape α=1 % | FRR α=5 % | Escape α=5 % | Rank corr. vs FP32 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rec in data["categories"]:
        t = rec["torch"]
        print(
            f"| {rec['category']} | {rec['bank_size']} | PyTorch {t['device']} FP32 | — | "
            f"{t['latency']['p50_ms']:.1f} | {t['latency']['p95_ms']:.1f} | | | | | | | |"
        )
        for name, v in rec["variants"].items():
            a = v["accuracy"]
            print(
                f"| {rec['category']} | {rec['bank_size']} | ORT CPU {name.removeprefix('onnx_')} | "
                f"{v['file_mb']} | {v['latency']['p50_ms']:.1f} | {v['latency']['p95_ms']:.1f} | "
                f"{a['image_auroc']:.3f} | {a['au_pro']:.3f} | {a['frr_a01'] * 100:.0f} % | "
                f"{a['escape_a01'] * 100:.0f} % | {a['frr_a05'] * 100:.0f} % | "
                f"{a['escape_a05'] * 100:.0f} % | {v['score_rank_corr_vs_fp32']:.4f} |"
            )
    print()
    for rec in data["categories"]:
        print(
            f"{rec['category']}: n_test {rec['n_test']}, n_cal {rec['n_calibration']}, "
            f"ONNX vs PyTorch max rel diff {rec['onnx_vs_torch_max_rel_diff']:.2e}, "
            f"MLflow {rec.get('mlflow_run_id')}"
        )


def main() -> None:
    path = Path(sys.argv[1])
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["meta"]["experiment"] == "EXP-001":
        exp001(data)
    else:
        exp002(data)


if __name__ == "__main__":
    main()
