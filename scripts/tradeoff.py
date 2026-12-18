"""Escape rate against false-reject rate as the threshold moves (EXP-001 trade-off chart).

Reads the committed per-image scores and the EXP-001 results, picks the best, median and
worst category by mean image AUROC, and writes ``results/EXP-001-tradeoff.json``:

    uv run python scripts/tradeoff.py results/EXP-001.json results/EXP-001/scores.csv \
        --out results/EXP-001-tradeoff.json
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from gutteil.tracking import derived_meta, write_json


def curve(labels: np.ndarray, scores: np.ndarray, max_points: int = 300) -> dict[str, list[float]]:
    """FRR and escape at every distinct threshold (reject if score > tau), thinned evenly."""
    taus = np.concatenate([[-np.inf], np.unique(scores)])
    good, bad = scores[labels == 0], scores[labels == 1]
    frr = np.array([(good > t).mean() for t in taus])
    esc = np.array([(bad <= t).mean() for t in taus])
    keep = np.unique(np.linspace(0, taus.size - 1, min(max_points, taus.size)).round().astype(int))
    return {"frr": frr[keep].round(6).tolist(), "escape": esc[keep].round(6).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("scores")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    test: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    with Path(args.scores).open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["set"] == "test":
                test[(r["category"], int(r["seed"]))].append((int(r["label"]), float(r["score"])))
    ranked = sorted(res["categories"], key=lambda c: c["image_auroc"]["estimate"])
    picks = {"worst": ranked[0], "median": ranked[(len(ranked) - 1) // 2], "best": ranked[-1]}
    out = []
    for role in ("best", "median", "worst"):
        c = picks[role]
        cat = c["category"]
        rows = np.array(test[(cat, 0)])
        points = [
            {
                "seed": p["seed"],
                "alpha": alpha,
                "frr": p["metrics"][f"frr_{tag}"],
                "escape": p["metrics"][f"escape_{tag}"],
            }
            for p in res["per_seed"]
            if p["category"] == cat
            for alpha, tag in ((0.01, "a01"), (0.05, "a05"))
        ]
        out.append(
            {
                "role": role,
                "category": cat,
                "image_auroc": c["image_auroc"]["estimate"],
                "curve": curve(rows[:, 0].astype(int), rows[:, 1]),
                "points": points,
            }
        )
    command = "uv run python " + " ".join(shlex.quote(a) for a in sys.argv)
    meta = derived_meta(
        source_meta=res["meta"],
        inputs={"EXP-001.json": Path(args.results), "scores.csv": Path(args.scores)},
        command=command,
    )
    write_json(Path(args.out), {"meta": meta, "categories": out})


if __name__ == "__main__":
    main()
