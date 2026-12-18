"""Diagnostic: are calibration scores and good test scores exchangeable?

The conformal guarantee assumes that the anomaly score of a good test image is drawn from the
same distribution as the calibration scores. This script checks that per category and seed,
using only the committed per-image scores (no data, no model):

    uv run python scripts/exchangeability.py results/EXP-001/scores.csv

Two tests:

* **Two-sample Kolmogorov-Smirnov** on the whole distributions (sensitive to shifts of the
  bulk, weak in the tail).
* **Exact tail test at the threshold.** With n calibration scores, threshold at the k-th order
  statistic and m good test images, exchangeability implies that the number X of good test
  images above the threshold is Beta-Binomial(m, n - k + 1, k). The p-value is
  P(X >= observed); a small value means more good parts were rejected than exchangeability
  allows, which is exactly the failure that matters for the false-reject guarantee.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from gutteil.tracking import derived_meta, write_json

ALPHAS = (0.01, 0.05)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--results", default=None, help="EXP-001.json (provenance for --out)")
    parser.add_argument("--out", default=None, help="also write the tests as JSON")
    args = parser.parse_args()
    with Path(args.scores).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cal: dict[tuple[str, int], list[float]] = defaultdict(list)
    good: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        key = (r["category"], int(r["seed"]))
        if r["set"] == "calibration":
            cal[key].append(float(r["score"]))
        elif r["label"] == "0":
            good[key].append(float(r["score"]))
    header = "| Category | median score: calibration / test good | KS p-value (seeds) |"
    for a in ALPHAS:
        header += f" good rejected at α={a * 100:g} % (seeds) | tail p-value α={a * 100:g} % |"
    print(header)
    print("|---|---|---|" + "---|---|" * len(ALPHAS))
    out: dict[str, Any] = {}
    for cat in sorted({k[0] for k in cal}):
        seeds = sorted(s for c, s in cal if c == cat)
        ks = [stats.ks_2samp(cal[(cat, s)], good[(cat, s)]).pvalue for s in seeds]
        c0 = np.median(np.concatenate([cal[(cat, s)] for s in seeds]))
        g0 = np.median(np.concatenate([good[(cat, s)] for s in seeds]))
        line = f"| {cat} | {c0:.3f} / {g0:.3f} | " + ", ".join(f"{p:.2g}" for p in ks) + " |"
        out[cat] = {"seeds": seeds, "ks_p": [float(p) for p in ks], "tail": {}}
        for alpha in ALPHAS:
            counts, pvals = [], []
            for s in seeds:
                c = np.sort(np.asarray(cal[(cat, s)]))
                g = np.asarray(good[(cat, s)])
                n, m = c.size, g.size
                k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
                x = int((g > c[k - 1]).sum())
                counts.append(f"{x}/{m}")
                pvals.append(float(stats.betabinom.sf(x - 1, m, n - k + 1, k)))
            line += " " + ", ".join(counts) + " | " + ", ".join(f"{p:.2g}" for p in pvals) + " |"
            out[cat]["tail"][f"{alpha:g}"] = {"rejected": counts, "p": pvals}
        print(line)
    if args.out:
        if not args.results:
            parser.error("--out needs --results")
        res = json.loads(Path(args.results).read_text(encoding="utf-8"))
        command = "uv run python " + " ".join(shlex.quote(a) for a in sys.argv)
        meta = derived_meta(
            source_meta=res["meta"],
            inputs={"EXP-001.json": Path(args.results), "scores.csv": Path(args.scores)},
            command=command,
        )
        write_json(Path(args.out), {"meta": meta, "categories": out})


if __name__ == "__main__":
    main()
