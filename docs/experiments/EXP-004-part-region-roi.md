# EXP-004: Does restricting the image score to the part region cut false rejects and escapes?

- **Date:** 2026-12-18
- **Status:** done. Adopted: the pre-registered criterion and all three guards hold.
- **Results file:** [`results/EXP-004.json`](../../results/EXP-004.json) · per-image scores and
  diagnostics [`results/EXP-004/scores.csv`](../../results/EXP-004/scores.csv) · **MLflow
  experiment:** `EXP-004` (36 runs, one per category and seed)
- **Code version:** `0fe63ae` (from the results file)

## Question

Two of the three false rejects in the EXP-001 failure grid fire on specks beside the part
(pcb2, right of the board; candle, in the image corner). A real station has a fixture: parts
sit in a known area. If the image score only looks at that area, do fewer good parts carry a
background score, the conformal threshold drop, and fewer defects escape?

## Pre-registered rule (fixed on good training images only)

The rule and the criterion below were committed (`ad68223`) before any test result with the
ROI was computed. They are unchanged here.

The ROI is estimated per category and seed from that seed's **fit images** (never calibration
or test images), at 256 × 256 (`gutteil.roi`, defaults of `RoiConfig`):

1. Background colour = median RGB of an 8-pixel frame around every fit image.
2. Foreground of an image = colour distance to the background above that image's Otsu
   threshold, cleaned with a 3 × 3 opening.
3. ROI = pixels that are foreground in at least 1 % of fit images; holes filled; dilated by a
   16-pixel disc (two patch strides), so that defects on a part's edge stay inside.
4. Patch mask on the 32 × 32 grid: a patch is inside if any of its pixels is.
5. Patch scores outside the ROI are set to zero before the image score (maximum) and the anomaly
   map are computed. The memory bank, coreset and all other settings are exactly those of EXP-001;
   the ROI and the baseline are scored from the same bank in the same run, so the comparison is
   paired on identical banks, calibration images and test images.

The parameters were chosen by looking at good training images of all 12 categories
(foreground frequency maps and the resulting regions), not at any test image score.

## Pre-registered adoption criterion

Over 12 categories × seeds 0, 1, 2, each variant recalibrated with split conformal on its own
calibration scores, paired differences ROI − baseline with 95 % cluster-bootstrap intervals
over test images (seeds averaged per image, resampling within category):

- **Primary:** the pooled escape rate at α = 1 % falls: the interval of the difference lies
  entirely below 0.
- **Guard 1:** the pooled escape rate at α = 5 % does not rise by more than 1 point: the upper
  bound of the difference is at most +1.0 point.
- **Guard 2:** with the ROI, the pooled false-reject rate interval at α = 1 % and at α = 5 %
  still reaches down to α or below.
- **Guard 3:** the mean image AUROC over categories falls by no more than 0.5 points.

The ROI is adopted as the pipeline default only if the primary criterion and all three guards
hold. Otherwise the result is recorded as negative and the pipeline stays as in EXP-001.

## Setup

| Item | Value |
|---|---|
| Data | VisA (fingerprint `d0e0cb68fd236138`), 12 categories, official test images |
| Split | EXP-001 protocol ([ADR-0006](../adr/0006-split-protocol.md)): per seed, fit / calibration from the training good images, at least 100 calibration images |
| Model | EXP-001 setting: PatchCore, WRN-50 layer2+3, 256 px, 10 % coreset, σ = 4; baseline and ROI scored from the same bank |
| Seeds | 0, 1, 2 (split and coreset) |
| Intervals | 95 % percentile cluster bootstrap over test images, 2,000 resamples, seeds averaged; differences paired on the same resamples |
| Hardware | Apple M5 laptop, 16 GB, MPS |
| Command | `uv run gutteil exp004` |
| Compute time / peak memory | 7,125 s (2.0 h) on the process clock; peak resident memory 5,614 MB, above Track A's 5 GB budget ([FAIL-013](../failures/FAIL-013-embedding-store-held-twice.md)) |

The run took 19.9 h from start to finish because the laptop slept for about 17 hours in the
middle; the process clock does not advance during sleep, so the compute time above is the
active time.

The baseline reproduces EXP-001 exactly: every per-seed metric and the pooled numbers below
equal those in [`results/EXP-001.json`](../../results/EXP-001.json) (largest difference 0).

## Results

### Decision checks (computed in code, `gutteil.roi_eval.adoption_decision`)

| Check | Value | Limit | Result |
|---|---|---|---|
| Primary: escape α = 1 %, ROI − baseline | −1.8 points [−2.2, −1.3] | upper bound < 0 | ✅ |
| Guard 1: escape α = 5 %, ROI − baseline | −2.1 points [−2.8, −1.5] | upper bound ≤ +1.0 | ✅ |
| Guard 2: FRR α = 1 % with the ROI | 1.3 % [0.7, 1.9] | lower bound ≤ 1 % | ✅ |
| Guard 2: FRR α = 5 % with the ROI | 5.7 % [4.4, 7.1] | lower bound ≤ 5 % | ✅ |
| Guard 3: mean image AUROC, ROI − baseline | +0.29 points [+0.06, +0.56] | ≥ −0.5 | ✅ |

### Pooled over 12 categories (962 good and 1,200 defective test images)

| Metric | Baseline (EXP-001) | ROI | ROI − baseline (points, paired) |
|---|---|---|---|
| False-reject rate, α = 1 % | 1.2 % [0.7, 1.7] | 1.3 % [0.7, 1.9] | +0.1 [−0.1, +0.3] |
| Escape rate, α = 1 % | 46.1 % [44.1, 48.1] | **44.4 %** [42.4, 46.4] | **−1.8** [−2.2, −1.3] |
| False-reject rate, α = 5 % | 5.1 % [3.8, 6.5] | 5.7 % [4.4, 7.1] | +0.6 [−0.1, +1.2] |
| Escape rate, α = 5 % | 26.7 % [24.6, 28.7] | **24.5 %** [22.7, 26.5] | **−2.1** [−2.8, −1.5] |
| Image AUROC, mean of categories | 92.0 [91.0, 93.1] | 92.3 [91.3, 93.3] | +0.29 [+0.06, +0.56] |
| AU-PRO (30 % FPR), mean of categories | 89.4 | 91.4 | +2.0 |
| Pixel AUROC, mean of categories | 98.4 | 98.2 | −0.2 |
| Pixel AP, mean of categories | 39.9 | 40.1 | +0.2 |

Micro (pooled over images) and macro (mean of categories) escape rates agree to 0.1 points; the
paired macro differences are −1.7 [−2.2, −1.3] at α = 1 % and −2.1 [−2.8, −1.5] at α = 5 %.

### Per category (seeds averaged; ROI rate with its 95 % interval), worst escape first

| Category | ROI share of image | Image AUROC | FRR α = 1 % | Escape α = 1 % | FRR α = 5 % | Escape α = 5 % |
|---|---|---|---|---|---|---|
| macaroni2 | 0.87 | 0.642 → 0.642 | 1 → 1 % [0, 2] | 98 → 98 % [96, 100] | 4 → 6 % [2, 10] | 86 → 85 % [79, 91] |
| macaroni1 | 0.56 | 0.903 → **0.931** | 0 → 0 % [0, 0] | 94 → **89 %** [84, 94] | 2 → 1 % [0, 2] | 57 → 53 % [44, 63] |
| capsules | 0.98 | 0.750 → 0.750 | 2 → 2 % [0, 6] | 61 → 61 % [52, 70] | 5 → 5 % [0, 12] | 55 → 55 % [46, 64] |
| cashew | 0.37 | 0.976 → 0.976 | 0 → 0 % [0, 0] | 50 → 50 % [42, 59] | 1 → 2 % [0, 6] | 24 → 19 % [12, 26] |
| candle | 0.76 | 0.971 → 0.971 | 1 → 1 % [0, 3] | 48 → 46 % [38, 54] | 4 → 6 % [2, 10] | 17 → 12 % [6, 18] |
| pcb3 | 0.40 | 0.960 → 0.958 | 1 → 1 % [0, 2] | 46 → 46 % [37, 54] | 5 → 6 % [2, 11] | 24 → 21 % [13, 28] |
| pcb1 | 0.53 | 0.970 → 0.977 | **4 → 3 %** [1, 6] | 41 → 38 % [31, 44] | **10 → 9 %** [4, 15] | 8 → 5 % [2, 9] |
| pcb2 | 0.52 | 0.944 → 0.944 | 2 → 2 % [0, 5] | 39 → 37 % [29, 46] | 4 → 6 % [2, 10] | 19 → 19 % [12, 27] |
| fryum | 0.36 | 0.937 → 0.935 | 1 → 2 % [0, 5] | 36 → **30 %** [21, 38] | 6 → 9 % [3, 17] | 23 → 17 % [11, 24] |
| pipe_fryum | 0.28 | 0.997 → 0.997 | 1 → 1 % [0, 2] | 24 → 24 % [19, 30] | 9 → 12 % [5, 21] | 2 → 1 % [0, 3] |
| pcb4 | 0.50 | 0.995 → 0.995 | 1 → 1 % [0, 4] | 11 → 8 % [3, 13] | 8 → 7 % [3, 12] | 2 → 2 % [0, 5] |
| chewinggum | 0.46 | 0.996 → 0.997 | 0 → 0 % [0, 0] | 5 → 5 % [1, 10] | 0 → 0 % [0, 0] | 4 → 5 % [1, 10] |

### Boundary cost

Defects whose ground-truth mask is not entirely inside the ROI could be hidden by it.

| Defects | Image–seed pairs | Escape α = 1 %, baseline | Escape α = 1 %, ROI |
|---|---|---|---|
| Mask entirely inside the ROI | 3,528 | 46.8 % | 45.0 % |
| Mask partly outside the ROI | 72 (2 %; 25 images) | 12.5 % | 12.5 % |

None of the 72 pairs changes its escape status with the ROI: the 16-pixel dilation keeps edge
defects in. The pairs are few, so this bounds the cost only roughly.

## Analysis

- **The ROI helps where background exists and the part does not fill the frame.** The four
  categories where nearly the whole image is part (capsules 0.98, macaroni2 0.87) or where the
  baseline is already near its floor (chewinggum, pipe_fryum) do not change. The gains come
  from macaroni1 (−5 points escape at α = 1 %, +2.8 points AUROC), fryum (−6), pcb1, pcb4,
  candle and cashew at α = 5 %.
- **The gain is modest.** −1.8 points of escape at α = 1 % is real (the paired interval excludes
  0 by a wide margin) but leaves 44 % of defects escaping at the 1 % budget. Background specks
  were one cause of high calibration scores, not the main one. The large escape rates of
  macaroni2, macaroni1 and capsules are a feature problem, not a background problem.
- **False rejects at α = 5 % rose slightly** (+0.6 points [−0.1, +1.2], not significant; candle,
  fryum, pcb2 and pipe_fryum +2 to +3 points). A plausible mechanism: masking lowers the
  calibration scores of images whose maximum used to be a background speck, so the threshold
  drops (it is lower in 28 of 36 category–seed pairs at α = 5 % and in 11 of 36 at α = 1 %,
  never higher); good test parts whose maximum is on the part are then a little more likely to
  cross it. EXP-005 checks the per-category gate on the ROI pipeline.
- **Pixel metrics:** AU-PRO +2.0 points because background false positives in the maps are
  zeroed; pixel AUROC −0.2 points because zeroed pixels tie at the bottom of the ranking.
- **pcb1 is still out of budget** at both α (3 % at 1 %, 9 % at 5 %): the ROI does not fix it.
  EXP-005 diagnoses why.

## Decision

The pre-registered criterion holds, so the ROI is **adopted as the pipeline default**
([ADR-0021](../adr/0021-part-region-roi-in-the-graph.md)):

- The ROI is estimated from the fit images when a model is built and stored **inside the
  exported ONNX graph** as a constant patch mask of the scorer (`PatchCoreScorer(roi=...)`), so
  every runtime applies it without a code change and the package manifest's
  `preprocessing.roi_mask` stays `null` ([ADR-0018](../adr/0018-model-package-format.md)).
- EXP-005 (gate verdicts, pcb1) and EXP-006 (INT8 accuracy) run on the ROI pipeline.
- EXP-001 stays the published baseline; the README reports both.

## What this does not show

- That the rule transfers to a real station: VisA backgrounds are plain and the parts sit in
  roughly the same place. A station with a fixture would use the fixture's known region
  instead of estimating one.
- That 16 pixels of dilation is enough for every defect type: only 2 % of defect masks touch
  the outside of the ROI, so the boundary cost is measured on 72 image–seed pairs.
- Anything about the edge model (1 % bank, INT8): that is EXP-006.

## Links

- Results: [`results/EXP-004.json`](../../results/EXP-004.json),
  [`results/EXP-004/scores.csv`](../../results/EXP-004/scores.csv) (per image and seed: both
  scores, argmax patch, whether it lies in the ROI, brightness, part position and size, share
  of the defect inside the ROI)
- Code: `src/gutteil/roi.py`, `src/gutteil/roi_eval.py`, `gutteil exp004`
- [EXP-001](EXP-001-patchcore-visa-conformal.md) · [EXP-005](EXP-005-gate-verdicts-pcb1.md) ·
  [ADR-0021](../adr/0021-part-region-roi-in-the-graph.md) ·
  [FAIL-013](../failures/FAIL-013-embedding-store-held-twice.md)
