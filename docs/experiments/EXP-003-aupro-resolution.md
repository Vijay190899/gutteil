# EXP-003: Does the evaluation resolution explain our AU-PRO?

- **Date:** 2026-12-18
- **Status:** done
- **Results file:** [`results/EXP-003.json`](../../results/EXP-003.json)
- **Code version:** `a1453ddb447f2dcba35b0ce637481b8eadd8b663` (captured at start; clean worktree)

## Question

EXP-001 reports a mean AU-PRO (30 % FPR) of 89.4 on VisA; Batzner et al. (EfficientAD, WACV
2024, Table 12) report 79.7 for PatchCore. EXP-001 computes pixel metrics at the model's working
resolution (256 × 256, masks resized with nearest-neighbour), whereas EfficientAD resizes each
anomaly map back to the image's original size. Does that difference explain a 10-point gap?

## Hypothesis

Downscaling to 256 × 256 merges or enlarges small defect regions relative to the image and could
inflate AU-PRO. If so, AU-PRO at native resolution falls substantially (several points). If it
changes by about a point, resolution is not the explanation.

## Setup

| Item | Value |
|---|---|
| Data | VisA (fingerprint `d0e0cb68fd236138`); cashew, pcb1, macaroni2 (a single-instance object, a PCB, the worst category) |
| Model | exactly EXP-001 seed 0: same split, 10 % coreset, seed, WRN-50, 256 × 256 |
| Metric | AU-PRO to 30 % FPR three ways: exact at 256 × 256 (EXP-001's code); binned at 256 × 256 (4,000 bins, checks the binning error); binned at native resolution (each map bilinearly upsampled to the stored image size, e.g. 1,404 × 1,070, against the full-resolution mask) |
| Definition check | `gutteil.metrics.pro_curve` follows Bergmann et al. (IJCV 2021): 8-connected regions weighted equally, FPR over all defect-free pixels of all test images (good images included), interpolation at 0.3, divided by 0.3; tested against a brute-force per-threshold implementation. The binned variant is tested against the exact one (`tests/test_metrics.py`). |
| Hardware | Apple M5 laptop (MPS), shared |
| Command | `uv run gutteil exp003` |
| Wall time | 465 s; maximum RSS 4.7 GB |

## Results

| Category | Native size (H × W) | AU-PRO, 256 px exact | AU-PRO, 256 px binned | AU-PRO, native binned | Native − 256 px (points) |
|---|---|---|---|---|---|
| cashew | 1,176 × 1,274 | 0.9496 | 0.9496 | 0.9357 | −1.4 |
| pcb1 | 1,070 × 1,404 | 0.9368 | 0.9368 | 0.9330 | −0.4 |
| macaroni2 | 1,000 × 1,500 | 0.8681 | 0.8681 | 0.8926 | +2.5 |
| **mean** | | **0.9182** | 0.9182 | **0.9205** | +0.2 |

The exact 256 px values reproduce EXP-001 seed 0 (cashew 0.9496, pcb1 0.937), and binning
changes the metric by less than 10⁻⁵.

## Analysis

**The hypothesis fails: resolution does not explain the gap.** Evaluating at native resolution
moves AU-PRO by −1.4 to +2.5 points, +0.2 on average over three categories. A 10-point gap to the
published 79.7 needs another explanation.

**The definition is not the explanation either.** Our AU-PRO is checked against a brute-force
implementation of the published definition, includes good images in the false-positive rate, and
uses 8-connected regions; nothing in the code or the check points to a difference.

**Candidate explanations we cannot separate here:** EfficientAD's PatchCore uses a WideResNet-101,
a 1 % coreset and 224 × 224 inputs; EXP-002 shows that a 1 % bank alone lowers AU-PRO by 0.5–8.5
points on the three categories it measured (macaroni2: 0.863 → 0.778). Their per-category numbers
are not available to us (the linked per-scenario file no longer downloads), so the comparison
stays at the level of means.

## Decision

- EXP-001 and the README no longer suggest that our AU-PRO reflects a lower evaluation
  resolution. The comparison chart and text state that settings differ and the AU-PRO gap is not
  explained; no claim of a better AU-PRO is made.
- Pixel metrics stay at 256 × 256 for speed; native-resolution AU-PRO is available through
  `gutteil exp003` when a comparison needs it.

## What this does not show

- All 12 categories (three were measured).
- Any of the other setting differences in isolation (backbone, input size), which would need a
  WRN-101, 224 px run.
- Other seeds (seed 0 only).

## Links

- [EXP-001](EXP-001-patchcore-visa-conformal.md) · [EXP-002](EXP-002-onnx-latency-int8.md) ·
  `src/gutteil/resolution.py` · `src/gutteil/metrics.py`
