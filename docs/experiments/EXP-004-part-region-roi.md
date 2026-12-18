# EXP-004: Does restricting the image score to the part region cut false rejects and escapes?

- **Date:** 2026-12-18
- **Status:** pre-registered (rule and criterion fixed before any test result with the ROI was computed)
- **Results file:** `results/EXP-004.json` (when run)

## Question

Two of the three false rejects in the EXP-001 failure grid fire on specks beside the part
(pcb2, right of the board; candle, in the image corner). A real station has a fixture: parts
sit in a known area. If the image score only looks at that area, do fewer good parts carry a
background score, the conformal threshold drop, and fewer defects escape?

## Pre-registered rule (fixed on good training images only)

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
   paired on identical banks, thresholds' calibration images and test images.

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

Reported in any case: per-category deltas, the AU-PRO change, the share of the image each ROI
covers, and the **boundary cost**: the escape rate of defects whose mask is not entirely inside
the ROI, against those that are.

## Command

`uv run gutteil exp004` (12 categories × 3 seeds; about 100 minutes on the M5 laptop).
