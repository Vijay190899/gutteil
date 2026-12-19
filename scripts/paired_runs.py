"""Paired image-AUROC difference between two evaluation runs on the same test images.

Both runs must have scored the same test images with the same seeds (for example EXP-001 and
EXP-007, which differ only in backbone, resolution and coreset). For every category the
seed-averaged image AUROC of each run is bootstrapped with identical resamples of test images
(stratified by label), so the difference B - A gets a paired 95 % interval; the mean over
categories is resampled the same way.

    uv run python scripts/paired_runs.py results/EXP-001/scores.csv results/EXP-007/scores.csv \
        --results-a results/EXP-001.json --results-b results/EXP-007.json \
        --out results/EXP-007-vs-EXP-001.json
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

from gutteil.bootstrap import auroc_bootstrap
from gutteil.tracking import derived_meta, write_json

Table = dict[str, tuple[list[str], np.ndarray, np.ndarray]]


def load_test_scores(path: Path) -> Table:
    """Per category: test image keys, labels, and scores (images x seeds)."""
    rows: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    labels: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["set"] != "test":
                continue
            rows[r["category"]][r["image"]][int(r["seed"])] = float(r["score"])
            labels[r["image"]] = int(r["label"])
    out: Table = {}
    for cat, per_image in rows.items():
        keys = sorted(per_image)
        seeds = sorted(per_image[keys[0]])
        y = np.array([labels[k] for k in keys])
        s = np.array([[per_image[k][sd] for sd in seeds] for k in keys])
        out[cat] = (keys, y, s)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores_a")
    parser.add_argument("scores_b")
    parser.add_argument("--results-a", required=True)
    parser.add_argument("--results-b", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    a, b = load_test_scores(Path(args.scores_a)), load_test_scores(Path(args.scores_b))
    if sorted(a) != sorted(b):
        raise SystemExit("the two runs cover different categories")
    per_cat: dict[str, Any] = {}
    boots = []
    for i, cat in enumerate(sorted(a)):
        ka, ya, sa = a[cat]
        kb, yb, sb = b[cat]
        if ka != kb or not np.array_equal(ya, yb):
            raise SystemExit(f"{cat}: the two runs scored different test images")
        ea, ba = auroc_bootstrap(ya, sa, n_boot=args.n_boot, seed=i)
        eb, bb = auroc_bootstrap(yb, sb, n_boot=args.n_boot, seed=i)  # same resamples
        d = bb - ba
        lo, hi = np.percentile(d, [2.5, 97.5])
        per_cat[cat] = {
            "auroc_a": ea,
            "auroc_b": eb,
            "diff": {"estimate": eb - ea, "ci_low": float(lo), "ci_high": float(hi)},
            "n_test": len(ka),
        }
        boots.append(d)
    mean_boot = np.mean(np.stack(boots), axis=0)
    lo, hi = np.percentile(mean_boot, [2.5, 97.5])
    ra = json.loads(Path(args.results_a).read_text(encoding="utf-8"))
    rb = json.loads(Path(args.results_b).read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "runs": {"a": ra["meta"]["experiment"], "b": rb["meta"]["experiment"]},
        "image_auroc_mean": {
            "a": float(np.mean([v["auroc_a"] for v in per_cat.values()])),
            "b": float(np.mean([v["auroc_b"] for v in per_cat.values()])),
            "diff": {
                "estimate": float(np.mean([v["diff"]["estimate"] for v in per_cat.values()])),
                "ci_low": float(lo),
                "ci_high": float(hi),
            },
        },
        "au_pro_mean": {
            "a": ra["overall"]["au_pro_mean"]["mean"],
            "b": rb["overall"]["au_pro_mean"]["mean"],
        },
        "categories": per_cat,
        "n_boot": args.n_boot,
        "ci_method": "percentile bootstrap over test images, stratified by label, seeds "
        "averaged, identical resamples for both runs",
    }
    report["meta"] = derived_meta(
        source_meta=rb["meta"],
        inputs={
            Path(args.results_a).name: Path(args.results_a),
            Path(args.results_b).name: Path(args.results_b),
            "scores_a.csv": Path(args.scores_a),
            "scores_b.csv": Path(args.scores_b),
        },
        command="uv run python " + " ".join(shlex.quote(x) for x in sys.argv),
    )
    write_json(Path(args.out), report)
    m = report["image_auroc_mean"]
    print(
        f"image AUROC {m['a'] * 100:.1f} -> {m['b'] * 100:.1f}, diff "
        f"{m['diff']['estimate'] * 100:+.2f} [{m['diff']['ci_low'] * 100:+.2f}, "
        f"{m['diff']['ci_high'] * 100:+.2f}] points"
    )
    for cat, v in per_cat.items():
        d = v["diff"]
        print(
            f"| {cat} | {v['auroc_a']:.3f} | {v['auroc_b']:.3f} | {d['estimate'] * 100:+.1f} "
            f"[{d['ci_low'] * 100:+.1f}, {d['ci_high'] * 100:+.1f}] |"
        )


if __name__ == "__main__":
    main()
