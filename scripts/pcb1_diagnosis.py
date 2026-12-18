"""EXP-005, pcb1 diagnosis: what makes good test boards score above the calibration boards?

Reads the per-image scores and diagnostics of EXP-004 and the pcb1 images, and checks the
candidate causes one by one:

- **Sub-population:** pcb1 boards are photographed in two orientations, pins above the board or
  rotated by 180 degrees with the pins below it. Every image is labelled (blue board found by
  colour, light pins searched in a band above and below it); the orientation mix and the score
  distribution of fit, calibration and good test images are compared, and the image AUROC is
  checked for riding on orientation (defective test boards are almost all of one orientation).
- **Position:** rank correlation of the part's vertical and horizontal position with the score
  on good test images, within each orientation (position and orientation are confounded).
- **Background specks:** where the highest patch score sits: on the part, on the background
  inside the ROI, or outside the ROI (patch location from the baseline map; a patch is on the
  part when at least half of its pixels are foreground).
- **False rejects at alpha = 1 %:** each one with its orientation and the location of its peak.

    uv run python scripts/pcb1_diagnosis.py results/EXP-004/scores.csv \
        --results results/EXP-004.json --variant roi --out results/EXP-005-pcb1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage, stats
from sklearn.metrics import roc_auc_score

from gutteil.calibration import split_conformal_threshold
from gutteil.data.splits import make_split
from gutteil.data.visa import load_image
from gutteil.evaluate import load_catalogue
from gutteil.roi import DEFAULT_ROI, background_colour, foreground
from gutteil.tracking import derived_meta, write_json

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = "pcb1"
SIZE = 256
GRID = 32


def board_orientation(img: npt.NDArray[np.uint8], band: int = 27) -> str:
    """'up' if the pins stand above the blue board, 'down' if below (256 px images)."""
    x = img.astype(np.int32)
    blue = (x[..., 2] > x[..., 0] + 40) & (x[..., 2] > 120)
    rows = np.where(blue.mean(axis=1) > 0.25)[0]
    cols = np.where(blue.mean(axis=0) > 0.25)[0]
    if rows.size == 0 or cols.size == 0:
        raise ValueError("no blue board found")
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    light = x.mean(axis=2) > 150
    above = light[max(0, top - band - 3) : max(0, top - 3), left:right]
    below = light[bottom + 3 : bottom + band + 3, left:right]
    up = above.mean() if above.size else 0.0
    down = below.mean() if below.size else 0.0
    return "up" if up > down else "down"


def peak_on_part(part: npt.NDArray[np.bool_], r: int, c: int) -> bool:
    """True if at least half of the pixels of grid cell (r, c) belong to the part."""
    cell = SIZE // GRID
    return bool(part[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell].mean() >= 0.5)


def summary(scores: list[float]) -> dict[str, float]:
    a = np.asarray(scores)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "q90": float(np.quantile(a, 0.9)),
        "max": float(a.max()),
    }


Labels = tuple[dict[str, str], dict[str, npt.NDArray[np.bool_]], dict[str, dict[str, Counter[str]]]]


def label_images(root: Path, split_csv: Path, seeds: list[int]) -> Labels:
    """Orientation and part mask of every pcb1 image; orientation mix per seed and set."""
    catalogue = load_catalogue(split_csv)
    orient: dict[str, str] = {}
    part: dict[str, npt.NDArray[np.bool_]] = {}
    mix: dict[str, dict[str, Counter[str]]] = {}
    first = make_split(catalogue, CATEGORY, seeds[0], min_cal=100)
    bg = background_colour([load_image(root, s, SIZE) for s in first.fit], DEFAULT_ROI.border_px)
    for seed in seeds:
        sp = make_split(catalogue, CATEGORY, seed, min_cal=100)
        mix[str(seed)] = {}
        for name, samples in (("fit", sp.fit), ("calibration", sp.calibration), ("test", sp.test)):
            for s in samples:
                if s.key not in orient:
                    img = load_image(root, s, SIZE)
                    orient[s.key] = board_orientation(img)
                    part[s.key] = np.asarray(
                        ndimage.binary_fill_holes(foreground(img, bg, DEFAULT_ROI.open_px)),
                        dtype=bool,
                    )
            mix[str(seed)][name] = Counter(
                f"{'defective' if s.label else 'good'}_{orient[s.key]}" for s in samples
            )
    return orient, part, mix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--results", required=True, help="EXP-004.json (provenance)")
    parser.add_argument("--variant", choices=("base", "roi"), required=True)
    parser.add_argument("--data-root", default=str(ROOT / "data" / "visa"))
    parser.add_argument("--split-csv", default=str(ROOT / "data" / "split_csv" / "1cls.csv"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    column = f"score_{args.variant}"
    with Path(args.scores).open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["category"] == CATEGORY]
    seeds = sorted({int(r["seed"]) for r in rows})
    orient, part, mix = label_images(Path(args.data_root), Path(args.split_csv), seeds)

    def location(r: dict[str, str]) -> str:
        if r["argmax_in_roi"] != "1":
            return "outside_roi"
        on = peak_on_part(part[r["image"]], int(r["argmax_r"]), int(r["argmax_c"]))
        return "part" if on else "background_in_roi"

    by_seed: dict[int, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_seed[int(r["seed"])][r["set"]].append(r)
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    peaks: dict[str, Counter[str]] = defaultdict(Counter)
    peak_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    false_rejects: list[dict[str, Any]] = []
    for seed in seeds:
        cal = by_seed[seed]["calibration"]
        thr = split_conformal_threshold(np.array([float(r[column]) for r in cal]), 0.01).threshold
        good = [r for r in by_seed[seed]["test"] if r["label"] == "0"]
        for name, group in (("calibration", cal), ("test_good", good)):
            for r in group:
                scores[name][orient[r["image"]]].append(float(r[column]))
                peaks[name][location(r)] += 1
                peak_scores[name][location(r)].append(float(r[column]))
        for r in good:
            if float(r[column]) > thr:
                false_rejects.append(
                    {
                        "seed": seed,
                        "image": r["image"],
                        "score": float(r[column]),
                        "threshold": thr,
                        "orientation": orient[r["image"]],
                        "peak": location(r),
                        "argmax_rc": [int(r["argmax_r"]), int(r["argmax_c"])],
                    }
                )
    good0 = [r for r in by_seed[seeds[0]]["test"] if r["label"] == "0"]
    cal0 = by_seed[seeds[0]]["calibration"]
    peak_ks: dict[str, Any] = {}
    for loc in ("part", "background_in_roi", "outside_roi"):
        a = [float(r[column]) for r in cal0 if location(r) == loc]
        b = [float(r[column]) for r in good0 if location(r) == loc]
        if a and b:
            ks = stats.ks_2samp(a, b)
            peak_ks[loc] = {
                "n_calibration": len(a),
                "n_test_good": len(b),
                "ks_p": float(ks.pvalue),
            }
    position: dict[str, Any] = {}
    for o in ("up", "down"):
        sel = [r for r in good0 if orient[r["image"]] == o]
        sc = np.array([float(r[column]) for r in sel])
        position[o] = {"n": len(sel)}
        for f in ("fg_cx", "fg_cy"):
            rho = stats.spearmanr(np.array([float(r[f]) for r in sel]), sc)
            position[o][f] = {"spearman": float(rho.statistic), "p": float(rho.pvalue)}
    per_image: dict[str, list[float]] = defaultdict(list)
    labels: dict[str, int] = {}
    for r in rows:
        if r["set"] == "test":
            per_image[r["image"]].append(float(r[column]))
            labels[r["image"]] = int(r["label"])
    keys = sorted(per_image)
    y = np.array([labels[k] for k in keys])
    s = np.array([np.mean(per_image[k]) for k in keys])
    down = np.array([orient[k] == "down" for k in keys])
    m0 = mix[str(seeds[0])]
    cal_down, cal_up = m0["calibration"]["good_down"], m0["calibration"]["good_up"]
    test_down, test_up = m0["test"]["good_down"], m0["test"]["good_up"]
    report: dict[str, Any] = {
        "variant": args.variant,
        "orientation_mix": {k: {n: dict(c) for n, c in v.items()} for k, v in mix.items()},
        "mix_test_good_vs_calibration_seed0_fisher_p": float(
            stats.fisher_exact([[cal_down, cal_up], [test_down, test_up]]).pvalue
        ),
        "scores_by_orientation_pooled_over_seeds": {
            k: {o: summary(v) for o, v in d.items()} for k, d in scores.items()
        },
        "position_within_orientation_test_good_seed0": position,
        "peak_location_pooled_over_seeds": {k: dict(v) for k, v in peaks.items()},
        "scores_by_peak_location_pooled_over_seeds": {
            k: {loc: summary(v) for loc, v in d.items()} for k, d in peak_scores.items()
        },
        "peak_location_scores_ks_seed0": peak_ks,
        "false_rejects_a01": false_rejects,
        "image_auroc": {
            "all": float(roc_auc_score(y, s)),
            "orientation_only": float(roc_auc_score(y, down.astype(float))),
            "within_down": float(roc_auc_score(y[down], s[down])),
            "n_down": int(down.sum()),
            "n_defective_down": int(y[down].sum()),
        },
    }
    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    report["meta"] = derived_meta(
        source_meta=res["meta"],
        inputs={"EXP-004.json": Path(args.results), "scores.csv": Path(args.scores)},
        command="uv run python " + " ".join(shlex.quote(a) for a in sys.argv),
    )
    report["meta"]["experiment"] = "EXP-005"
    write_json(Path(args.out), report)
    print(json.dumps({k: v for k, v in report.items() if k != "meta"}, indent=1))


if __name__ == "__main__":
    main()
