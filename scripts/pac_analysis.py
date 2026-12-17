"""What does the calibration-conditional guarantee cost? Recomputed from per-image scores.

For each category and seed, compare the marginal split-conformal threshold
(E[FRR] <= alpha) with the calibration-conditional one (P(FRR > alpha) <= delta), using only
the committed scores, and report the false-reject and escape rates each one gives:

    uv run python scripts/pac_analysis.py results/EXP-001/scores.csv --alpha 0.05 --delta 0.1
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from gutteil.calibration import pac_threshold, split_conformal_threshold
from gutteil.errors import InsufficientCalibrationError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.1)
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
    print(
        f"| **pooled** | | | {100 * np.mean(pooled['frr_marg']):.1f} % | "
        f"{100 * np.mean(pooled['frr_pac']):.1f} % | {100 * np.mean(pooled['esc_marg']):.1f} % | "
        f"{100 * np.mean(pooled['esc_pac']):.1f} % |"
    )


if __name__ == "__main__":
    main()
