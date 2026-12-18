# Evaluation protocol

This document fixes what is measured, on which images, and how uncertainty is reported. Code
that implements each rule is linked. Changing a rule needs a new ADR and a new experiment
number; old results stay as they are.

## 1. Task and decision

For each VisA category (one product variant), a station sees one image per part and must
**accept** (*Gutteil*) or **reject** (*Ausschuss*) it.

- The model produces an **image score** (largest nearest-neighbour patch distance) and an
  **anomaly map** (256 × 256).
- A part is **rejected when score > τ**, where τ is the split-conformal threshold for the
  plant's false-reject budget α ([ADR-0005](adr/0005-split-conformal-threshold.md)).
- Budgets evaluated: **α = 1 %** and **α = 5 %**.

## 2. Targets (labels)

- **Image label:** 0 = good, 1 = defective, from VisA's `1cls.csv` (`normal` / `anomaly`).
- **Pixel label:** VisA mask, resized to 256 × 256 with nearest-neighbour interpolation and
  binarised (any non-zero class id is a defect). Good images have an all-zero mask.
- Contracts (`gutteil.data.contracts`): a defective image must have a non-empty mask at the
  working resolution, a good image must have none, paths must match labels, and the train split
  holds good images only.

## 3. Splits

Per category `c` and seed `s ∈ {0, 1, 2}` ([ADR-0006](adr/0006-split-protocol.md),
`gutteil.data.splits`):

| Set | Source | Size | Used for |
|---|---|---|---|
| Fit | VisA train (good), after removing calibration | `N_train − n_cal` | memory bank only |
| Calibration | VisA train (good), seeded draw | `n_cal = max(⌈0.2 N_train⌉, 100)` | threshold τ only |
| Test | VisA test (good + defective), official | 150–201 | all reported metrics |

The draw sorts train-good paths, then applies a permutation from
`numpy.random.default_rng([s, sha256(c)[:8]])`.

Resulting sizes (identical for all seeds):

| Category | Train good | Fit | Calibration | Test good | Test defective |
|---|---|---|---|---|---|
| candle | 900 | 720 | 180 | 100 | 100 |
| capsules | 542 | 433 | 109 | 60 | 100 |
| cashew | 450 | 350 | 100 | 50 | 100 |
| chewinggum | 453 | 353 | 100 | 50 | 100 |
| fryum | 450 | 350 | 100 | 50 | 100 |
| macaroni1 | 900 | 720 | 180 | 100 | 100 |
| macaroni2 | 900 | 720 | 180 | 100 | 100 |
| pcb1 | 904 | 723 | 181 | 100 | 100 |
| pcb2 | 901 | 720 | 181 | 100 | 100 |
| pcb3 | 905 | 724 | 181 | 101 | 100 |
| pcb4 | 904 | 723 | 181 | 101 | 100 |
| pipe_fryum | 450 | 350 | 100 | 50 | 100 |
| **all** | **8,659** | | | **962** | **1,200** |

## 4. Leakage rules

1. No image may appear in more than one of fit, calibration, test (path check,
   `check_disjoint`, at every split and again in the pipeline).
2. No two files with identical bytes may sit on opposite sides of the train/test boundary
   (content check, `check_content_disjoint`, run by `make data`). Result on VisA: 10,821 files
   hashed, **no duplicates at all**.
3. The memory bank sees fit images only; calibration images are scored by a bank that never saw
   them.
4. τ is computed from calibration scores only. Test labels never influence τ, the coreset, the
   image size or any hyper-parameter.
5. Hyper-parameters (image size 256, coreset 10 %, σ = 4, k = 1, projection 128) are fixed from
   the PatchCore paper and common practice **before** looking at VisA test results; they are
   not tuned on the test split.
6. INT8 calibration (EXP-002) uses fit images only, never calibration or test images.
7. Failure-case figures are chosen after the fact for illustration and influence nothing.

## 5. Metrics

**Decision metrics (headline)** at the calibrated τ (`gutteil.metrics`):

- **False-reject rate (FRR)** = share of good test images with score > τ.
- **Escape rate** (*Schlupf*) = share of defective test images with score ≤ τ.
- Gate: FRR ≤ α within its 95 % interval, per category and pooled.

**Literature metrics (appendix):**

- **Image AUROC** of the image score.
- **Pixel AUROC** and **pixel AP** over all test pixels at 256 × 256, good images included (as
  the VisA authors do).
- **AU-PRO** up to a pixel FPR of 30 %, normalised by 0.3: connected defect regions
  (8-connectivity) are weighted equally; the FPR runs over all defect-free pixels of all test
  images; computed exactly from sorted scores with ties handled, and tested against a
  brute-force per-threshold implementation (`tests/test_metrics.py`).

Pixel metrics are computed at the model's working resolution (256 × 256), not at VisA's native
resolution (about 1,500 × 1,000). This is cheaper and common. EXP-003 measured what it changes:
AU-PRO at native resolution differs by −1.4 to +2.5 points on three categories
([EXP-003](experiments/EXP-003-aupro-resolution.md); `gutteil exp003` reproduces it).

## 6. Aggregation and uncertainty

- **Per category:** metrics are computed per seed and averaged over the three seeds.
- **Pooled (micro):** FRR over all 962 good test images (escape over all 1,200 defective);
  each image counts once, averaged over seeds.
- **Macro:** the mean of the 12 per-category rates; image AUROC and AU-PRO are reported as macro
  means, as the literature does.
- **Confidence intervals:** 95 % percentile bootstrap with 2,000 replicates.
  - The resampling unit is the **test image** (a cluster bootstrap): each test image is scored
    under all three seeds, so its three outcomes are dependent and are resampled together, and
    each replicate averages over seeds.
  - Pooled intervals resample **within each category** (stratified), keeping category sizes.
  - AUROC intervals resample good and defective images separately, so each replicate has both
    classes.
- **What the intervals cover:** test-set sampling and, through the seed average, part of the
  calibration-draw variability. Three seeds do not fully capture calibration variability; the
  spread of τ across seeds is reported alongside.
- **Pixel metrics** (pixel AUROC, AP, AU-PRO) are reported as mean ± standard deviation over
  seeds, without a bootstrap (re-running the 13-million-pixel PRO curve 2,000 times per category
  is not worth it for an appendix metric).

## 7. Slices and failure analysis

Every evaluation reports, **worst first**:

1. Categories by escape rate at α = 1 %, and by FRR above α.
2. For seed 0 at α = 1 %, the most confident escape (defective image with the lowest score) and
   the most confident false reject (good image with the highest score) per category, saved as
   small PNGs under `results/figures/` (part with true defect outline, map scaled so 1 = τ,
   overlay).
3. The spread of τ over seeds per category.

## 8. Reporting rules

- Every reported number comes from a committed file in `results/` that names the git commit
  (captured at run start), data fingerprint, seeds, hardware, wall time, peak memory and the
  command.
- Tables state n, the interval and the seeds. Worst numbers are shown, not hidden.
- Comparisons with published numbers name the exact table and its setting; differences in
  setting (resolution, crop, coreset, backbone, fit-set size) are listed.
- Each experiment record ends with a "What this does not show" section.

## 9. Own captures (stage 3)

Own parts photographed with `gutteil capture` follow the same protocol, with two additions
([ADR-0020](adr/0020-own-part-capture-and-split.md), [runbook](runbooks/capture.md)):

- **Split** (`gutteil own-split`): every defective image is a test image, `--test-good` good
  images (default 50) are test images, max(⌈0.2 n⌉, n_required(α)) of the remaining good images
  calibrate (n_required = 100 for α = 1 %, 20 for 5 %), and the rest fit the memory bank. The
  split refuses a budget it cannot certify.
- **Leakage rule:** frames saved without moving the part (same placement id in
  `capture_log.jsonl`) are near-duplicates and are assigned to the same split, as whole
  clusters. Byte-identical files are a contract violation. The data fingerprint is the SHA-256
  over every path and file hash.
- **Contract:** one image size per part, 8-bit RGB PNG, and file hashes equal to those in the
  capture log.
- **Model input:** the same preprocessing as VisA, recorded in the model package
  ([ADR-0018](adr/0018-model-package-format.md)). Frames are stored losslessly, so the C++
  runner and the Python reference see the same pixels.
