"""Compare EXP-001 with published PatchCore numbers on VisA, in the published metrics.

The VisA paper (Zou et al., ECCV 2022, arXiv:2207.14315v1, Table 6) reports PatchCore with a
WideResNet-50 and supervised ImageNet pre-training as means over the 12 objects:
image AU-PR 93.3, image AU-ROC 92.4, pixel AU-PR 38.4, pixel AU-ROC 98.4.
EfficientAD (Batzner et al., WACV 2024, arXiv:2303.14535v3, Tables 10 and 12) reports
PatchCore with a WideResNet-101, 1 % coreset, 224 x 224 input and no centre crop:
mean image AU-ROC 94.3 and mean AU-PRO (30 % FPR) 79.7 on VisA.

Image AU-PR is not stored in the results JSON, so it is recomputed here from the committed
per-image scores (seed-averaged per category, then averaged over categories):

    uv run python scripts/literature_check.py results/EXP-001.json results/EXP-001/scores.csv
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

PUBLISHED = {
    "VisA paper, Table 6 (PatchCore, WRN-50)": {
        "image_ap": 93.3,
        "image_auroc": 92.4,
        "pixel_ap": 38.4,
        "pixel_auroc": 98.4,
    },
    "EfficientAD, Tables 10/12 (PatchCore, WRN-101, 1 %, 224 px, no crop)": {
        "image_auroc": 94.3,
        "au_pro": 79.7,
    },
}


def main() -> None:
    results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    by_key: dict[tuple[str, int], tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    with Path(sys.argv[2]).open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["set"] != "test":
                continue
            labels, scores = by_key[(r["category"], int(r["seed"]))]
            labels.append(int(r["label"]))
            scores.append(float(r["score"]))
    cats = sorted({c for c, _ in by_key})
    image_ap, image_auroc = [], []
    for cat in cats:
        seeds = sorted(s for c, s in by_key if c == cat)
        image_ap.append(np.mean([average_precision_score(*by_key[(cat, s)]) for s in seeds]))
        image_auroc.append(np.mean([roc_auc_score(*by_key[(cat, s)]) for s in seeds]))
    ov = results["overall"]
    ours = {
        "image_ap": 100 * float(np.mean(image_ap)),
        "image_auroc": 100 * float(np.mean(image_auroc)),
        "pixel_ap": 100 * ov["pixel_ap_mean"]["mean"],
        "pixel_auroc": 100 * ov["pixel_auroc_mean"]["mean"],
        "au_pro": 100 * ov["au_pro_mean"]["mean"],
    }
    cols = ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "au_pro"]
    print("| Source | Image AU-ROC | Image AU-PR | Pixel AU-ROC | Pixel AU-PR | AU-PRO (30 %) |")
    print("|---|---|---|---|---|---|")
    meta = results["meta"]
    pc = results["config"]["patchcore"]
    label = (
        f"**This repo, EXP-001** (WRN-50, {pc['coreset_ratio'] * 100:g} % coreset, "
        f"{pc['image_size']} px, no crop, seeds {meta['seeds']})"
    )
    print(f"| {label} | " + " | ".join(f"{ours[c]:.1f}" for c in cols) + " |")
    for name, vals in PUBLISHED.items():
        print(
            f"| {name} | " + " | ".join(f"{vals[c]:.1f}" if c in vals else "—" for c in cols) + " |"
        )
    print()
    print("| Category | Image AU-ROC | Image AU-PR |")
    print("|---|---|---|")
    for cat, a, p in zip(cats, image_auroc, image_ap, strict=True):
        print(f"| {cat} | {100 * a:.1f} | {100 * p:.1f} |")


if __name__ == "__main__":
    main()
