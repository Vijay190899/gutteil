"""What does the calibration-conditional guarantee cost? Recomputed from per-image scores.

For each category and seed, compare the marginal split-conformal threshold
(E[FRR] <= alpha) with the calibration-conditional one (P(FRR > alpha) <= delta), using only
the committed scores, and report the false-reject and escape rates each one gives:

    uv run python scripts/pac_analysis.py results/EXP-001/scores.csv --alpha 0.05 --delta 0.1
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

from gutteil.calibration import (
    conformal_rank,
    min_calibration_size,
    pac_threshold,
    split_conformal_threshold,
)
from gutteil.errors import InsufficientCalibrationError
from gutteil.tracking import derived_meta, write_json


def frr_curve(alpha: float, n_max: int = 1000) -> dict[str, Any]:
    """Exact quantiles of the realised FRR of the conformal threshold for each n.

    For exchangeable continuous scores, FRR(tau_k) = 1 - F(s_(k)) ~ Beta(n - k + 1, k) with
    k = ceil((n + 1)(1 - alpha)); no simulation is involved.
    """
    n_min = min_calibration_size(alpha)
    grid = np.unique(np.concatenate([np.geomspace(10, n_max, 160).round(), [30, 99, n_min]]))
    ns = [int(n) for n in grid if n >= n_min]
    out: dict[str, Any] = {"alpha": alpha, "n_min": n_min, "n": ns, "k": []}
    for key in ("q05", "q50", "q95", "expected"):
        out[key] = []
    for n in ns:
        k = conformal_rank(n, alpha)
        a, b = n - k + 1, k
        q = stats.beta.ppf([0.05, 0.5, 0.95], a, b)
        out["k"].append(k)
        out["q05"].append(round(float(q[0]), 6))
        out["q50"].append(round(float(q[1]), 6))
        out["q95"].append(round(float(q[2]), 6))
        out["expected"].append(round(a / (n + 1), 6))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--results", default=None, help="EXP-001.json, needed for --curve-out")
    parser.add_argument("--curve-out", default=None, help="write the calibration-size JSON")
    args = parser.parse_args()
    cal: dict[tuple[str, int], list[float]] = defaultdict(list)
    test: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    with Path(args.scores).open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            key = (r["category"], int(r["seed"]))
            if r["set"] == "calibration":
                cal[key].append(float(r["score"]))
            else:
                test[key].append((int(r["label"]), float(r["score"])))
    print(
        f"alpha = {args.alpha:g}, delta = {args.delta:g}; rates are means over seeds, "
        "pooled rows weight every image equally\n"
    )
    print(
        "| Category | n cal | rank k marginal / PAC | FRR marginal | FRR PAC | Escape marginal | Escape PAC |"
    )
    print("|---|---|---|---|---|---|---|")
    pooled = defaultdict(list)
    for cat in sorted({c for c, _ in cal}):
        rows = defaultdict(list)
        ranks = None
        for seed in sorted(s for c, s in cal if c == cat):
            scores = np.array(cal[(cat, seed)])
            labels = np.array([lab for lab, _ in test[(cat, seed)]])
            s = np.array([sc for _, sc in test[(cat, seed)]])
            marg = split_conformal_threshold(scores, args.alpha)
            try:
                pac = pac_threshold(scores, args.alpha, args.delta)
            except InsufficientCalibrationError:
                pac = None
            ranks = (marg.rank, pac.rank if pac else None, scores.size)
            for name, th in (("marg", marg), ("pac", pac)):
                if th is None:
                    continue
                rej = s > th.threshold
                rows[f"frr_{name}"].append(rej[labels == 0].mean())
                rows[f"esc_{name}"].append((~rej[labels == 1]).mean())
                pooled[f"frr_{name}"].extend(rej[labels == 0])
                pooled[f"esc_{name}"].extend(~rej[labels == 1])
        assert ranks is not None
        k_pac = "n/a" if ranks[1] is None else str(ranks[1])

        def f(key: str, r: dict[str, list[float]] = rows) -> str:
            return f"{100 * np.mean(r[key]):.1f} %" if r[key] else "n/a"

        print(
            f"| {cat} | {ranks[2]} | {ranks[0]} / {k_pac} | {f('frr_marg')} | {f('frr_pac')} | "
            f"{f('esc_marg')} | {f('esc_pac')} |"
        )
    if args.curve_out:
        if not args.results:
            parser.error("--curve-out needs --results")
        res = json.loads(Path(args.results).read_text(encoding="utf-8"))
        n_cal = {c["category"]: c["n_cal"] for c in res["categories"]}
        realised = [
            {
                "category": r["category"],
                "seed": r["seed"],
                "n_cal": n_cal[r["category"]],
                "frr_a01": r["metrics"]["frr_a01"],
                "frr_a05": r["metrics"]["frr_a05"],
            }
            for r in sorted(res["per_seed"], key=lambda r: (r["category"], r["seed"]))
        ]
        curves = {"a01": frr_curve(0.01), "a05": frr_curve(0.05)}
        for tag, c in curves.items():
            top = max(*c["q95"], *(r[f"frr_{tag}"] for r in realised))
            c["ymax"] = round(float(np.ceil(top * 1.15 * 100) / 100), 2)
        command = "uv run python " + " ".join(shlex.quote(a) for a in sys.argv)
        write_json(
            Path(args.curve_out),
            {
                "meta": derived_meta(
                    source_meta=res["meta"],
                    inputs={"EXP-001.json": Path(args.results), "scores.csv": Path(args.scores)},
                    command=command,
                ),
                "curve": curves,
                "realised": realised,
            },
        )
    print(
        f"| **pooled** | | | {100 * np.mean(pooled['frr_marg']):.1f} % | "
        f"{100 * np.mean(pooled['frr_pac']):.1f} % | {100 * np.mean(pooled['esc_marg']):.1f} % | "
        f"{100 * np.mean(pooled['esc_pac']):.1f} % |"
    )


if __name__ == "__main__":
    main()
