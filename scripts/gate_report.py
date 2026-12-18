"""EXP-005: per-category gate verdicts and the pcb1 diagnosis, from stored per-image scores.

Reads the per-image CSV of EXP-004 (which carries baseline and ROI scores plus diagnostics),
picks the pipeline variant, and for every category, budget and threshold method reports the
false-reject and escape rates (seed-averaged, 95 % cluster-bootstrap intervals over test
images) and the gate verdict of ``gutteil.gate``. With ``--diagnose`` it also compares
calibration and good test images of one category on brightness, part position and size, and
where the highest patch score sits.

    uv run python scripts/gate_report.py results/EXP-004/scores.csv --results results/EXP-004.json \
        --variant roi --out results/EXP-005.json --diagnose pcb1
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from gutteil.bootstrap import pooled_rate_interval, rate_interval
from gutteil.calibration import alpha_tag, pac_threshold, split_conformal_threshold
from gutteil.errors import InsufficientCalibrationError
from gutteil.gate import flag_probability, gate_category, min_flagged
from gutteil.tracking import derived_meta, write_json

ALPHAS = (0.01, 0.05)
METHODS = ("marginal", "pac")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def by_category(rows: list[dict[str, str]], column: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"cal": defaultdict(list), "test": defaultdict(list)}
    )
    for r in rows:
        key = "cal" if r["set"] == "calibration" else "test"
        out[r["category"]][key][int(r["seed"])].append(r | {"score": float(r[column])})
    return out


def evaluate(data: dict[str, Any], alpha: float, method: str, delta: float) -> dict[str, Any]:
    seeds = sorted(data["cal"])
    cal = [np.array([r["score"] for r in data["cal"][s]]) for s in seeds]
    test = data["test"]
    labels = np.array([int(r["label"]) for r in test[seeds[0]]])
    scores = np.stack([[r["score"] for r in test[s]] for s in seeds], axis=1)
    verdict = gate_category(
        data["name"],
        cal,
        [scores[labels == 0, i] for i in range(len(seeds))],
        seeds,
        alpha,
        method=method,
        delta=delta,  # type: ignore[arg-type]
    )
    out: dict[str, Any] = {"verdict": verdict.to_dict()}
    if verdict.seeds:
        s0 = verdict.seeds[0]
        out["power"] = {
            "min_flagged": min_flagged(s0.n_good, s0.n_cal, s0.rank),
            **{
                f"flag_probability_at_{m}x_alpha": flag_probability(
                    m * alpha, s0.n_good, s0.n_cal, s0.rank
                )
                for m in (2, 3)
            },
        }
    try:
        thr = np.array(
            [
                (
                    split_conformal_threshold(c, alpha)
                    if method == "marginal"
                    else pac_threshold(c, alpha, delta)
                ).threshold
                for c in cal
            ]
        )
    except InsufficientCalibrationError:
        return out
    rejected = scores > thr[None, :]
    out["frr"] = rate_interval(rejected[labels == 0]).to_dict()
    out["escape"] = rate_interval(~rejected[labels == 1]).to_dict()
    out["_good"] = rejected[labels == 0]
    out["_bad"] = ~rejected[labels == 1]
    return out


def diagnose(data: dict[str, Any]) -> dict[str, Any]:
    """Calibration against good test images: brightness, position, size, argmax location."""
    seeds = sorted(data["cal"])
    s0 = seeds[0]
    cal = data["cal"][s0]
    good = [r for r in data["test"][s0] if r["label"] == "0"]
    out: dict[str, Any] = {}
    for f in ("brightness", "fg_cx", "fg_cy", "fg_area"):
        a = np.array([float(r[f]) for r in cal])
        b = np.array([float(r[f]) for r in good])
        ks = stats.ks_2samp(a, b)
        out[f] = {
            "calibration_median": float(np.median(a)),
            "test_good_median": float(np.median(b)),
            "ks_p": float(ks.pvalue),
        }
    sc = np.array([r["score"] for r in good])
    for f in ("brightness", "fg_cx", "fg_cy", "fg_area"):
        v = np.array([float(r[f]) for r in good])
        rho = stats.spearmanr(v, sc)
        out[f]["spearman_with_score_test_good"] = float(rho.statistic)
        out[f]["spearman_p"] = float(rho.pvalue)
    top = np.argsort(-sc)[: max(5, len(sc) // 10)]
    out["top_test_good"] = [
        {
            "image": good[i]["image"],
            "score": float(sc[i]),
            "argmax_rc": [int(good[i]["argmax_r"]), int(good[i]["argmax_c"])],
            "argmax_in_roi": good[i]["argmax_in_roi"] == "1",
            "brightness": float(good[i]["brightness"]),
        }
        for i in top
    ]
    ids_cal = np.array([int(Path(r["image"]).stem) for r in cal])
    ids_good = np.array([int(Path(r["image"]).stem) for r in good])
    out["image_id_ranges"] = {
        "calibration": [int(ids_cal.min()), int(ids_cal.max())],
        "test_good": [int(ids_good.min()), int(ids_good.max())],
        "ks_p": float(stats.ks_2samp(ids_cal, ids_good).pvalue),
        "spearman_id_with_score_test_good": float(stats.spearmanr(ids_good, sc).statistic),
    }
    return out


def fmt(iv: dict[str, float] | None) -> str:
    """'1.2 % [0.7, 1.7]' or a dash."""
    if not iv:
        return "—"
    return f"{iv['estimate'] * 100:.1f} % [{iv['ci_low'] * 100:.1f}, {iv['ci_high'] * 100:.1f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--results", required=True, help="EXP-004.json (provenance)")
    parser.add_argument("--variant", choices=("base", "roi"), required=True)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnose", nargs="*", default=[])
    args = parser.parse_args()
    rows = load_rows(Path(args.scores))
    cats = by_category(rows, f"score_{args.variant}")
    report: dict[str, Any] = {"variant": args.variant, "delta": args.delta, "categories": {}}
    pooled: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    print("| Category | α | Method | FRR | Escape | Verdict |")
    print("|---|---|---|---|---|---|")
    for name in sorted(cats):
        cats[name]["name"] = name
        entry: dict[str, Any] = {}
        for a in ALPHAS:
            for m in METHODS:
                res = evaluate(cats[name], a, m, args.delta)
                key = f"{alpha_tag(a)}_{m}"
                if "_good" in res:
                    pooled[key]["good"].append(res.pop("_good"))
                    pooled[key]["bad"].append(res.pop("_bad"))
                entry[key] = res
                frr = res.get("frr")
                esc = res.get("escape")
                print(
                    f"| {name} | {a * 100:g} % | {m} | {fmt(frr)} | {fmt(esc)} | "
                    f"{res['verdict']['reason']} |"
                )
        report["categories"][name] = entry
    report["pooled"] = {
        key: {
            "n_categories": len(v["good"]),
            "frr_micro": pooled_rate_interval(v["good"]).to_dict(),
            "escape_micro": pooled_rate_interval(v["bad"]).to_dict(),
        }
        for key, v in pooled.items()
    }
    report["diagnosis"] = {c: diagnose(cats[c]) for c in args.diagnose}
    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    command = "uv run python " + " ".join(shlex.quote(a) for a in sys.argv)
    report["meta"] = derived_meta(
        source_meta=res["meta"],
        inputs={"EXP-004.json": Path(args.results), "scores.csv": Path(args.scores)},
        command=command,
    )
    report["meta"]["experiment"] = "EXP-005"
    write_json(Path(args.out), report)
    for c, d in report["diagnosis"].items():
        print(f"\n{c}:", json.dumps({k: v for k, v in d.items() if k != "top_test_good"}, indent=1))


if __name__ == "__main__":
    main()
