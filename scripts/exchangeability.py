"""Diagnostic: are calibration scores and good test scores exchangeable?

The conformal guarantee assumes that the anomaly score of a good test image is drawn from the
same distribution as the calibration scores. This script compares the two per category and
seed with a two-sample Kolmogorov-Smirnov test, using only the committed per-image scores, so
it needs neither the data nor the model:

    uv run python scripts/exchangeability.py results/EXP-001/scores.csv

A small p-value means the good test images score differently from the held-out good train
images, which breaks the guarantee's assumption (it does not by itself say which way).
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def main() -> None:
    with Path(sys.argv[1]).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cal: dict[tuple[str, int], list[float]] = defaultdict(list)
    good: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        key = (r["category"], int(r["seed"]))
        if r["set"] == "calibration":
            cal[key].append(float(r["score"]))
        elif r["label"] == "0":
            good[key].append(float(r["score"]))
    print(
        "| Category | median score: calibration / test good | KS statistic (seeds) | "
        "KS p-value (seeds) | test good above calibration max |"
    )
    print("|---|---|---|---|---|")
    for cat in sorted({k[0] for k in cal}):
        seeds = sorted(s for c, s in cal if c == cat)
        ks = [stats.ks_2samp(cal[(cat, s)], good[(cat, s)]) for s in seeds]
        c0 = np.median(np.concatenate([cal[(cat, s)] for s in seeds]))
        g0 = np.median(np.concatenate([good[(cat, s)] for s in seeds]))
        above = np.mean([np.mean(np.array(good[(cat, s)]) > max(cal[(cat, s)])) for s in seeds])
        print(
            f"| {cat} | {c0:.3f} / {g0:.3f} | "
            + ", ".join(f"{k.statistic:.2f}" for k in ks)
            + " | "
            + ", ".join(f"{k.pvalue:.2g}" for k in ks)
            + f" | {above * 100:.1f} % |"
        )


if __name__ == "__main__":
    main()
