# EXP-007: Does Batzner et al.'s PatchCore setting reproduce their numbers with our implementation?

- **Date:** 2026-12-18
- **Status:** done. Image AUROC not reproduced; AU-PRO gap partly explained (reading fixed in
  the pre-registration, `b8b2d08`, before the run)
- **Results files:** [`results/EXP-007.json`](../../results/EXP-007.json) · per-image scores
  [`results/EXP-007/scores.csv`](../../results/EXP-007/scores.csv) · paired comparison with
  EXP-001 [`results/EXP-007-vs-EXP-001.json`](../../results/EXP-007-vs-EXP-001.json) ·
  **MLflow experiment:** `EXP-007`
- **Code version:** `b8b2d08` (from the results file; clean worktree)

## Question

EXP-001 (WRN-50, 256 px, 10 % coreset) gives a mean image AUROC of 92.0 and an AU-PRO of 89.4
on VisA. Batzner et al. (EfficientAD, WACV 2024, Tables 10 and 12) report 94.3 and 79.7 for
PatchCore with WRN-101, 224 × 224, a 1 % coreset and no crop. EXP-003 ruled out the evaluation
resolution as the cause of the AU-PRO gap. If our PatchCore is run in their setting, do its
numbers move to theirs?

## Setting

Exactly EXP-001 except the three settings Batzner et al. state:

| Item | EXP-001 | EXP-007 |
|---|---|---|
| Backbone | WideResNet-50-2, layer2 + layer3 | **WideResNet-101-2**, layer2 + layer3 (torchvision ImageNet weights) |
| Input | 256 × 256, no crop | **224 × 224**, no crop |
| Coreset | 10 % | **1 %** |
| Everything else | split, seeds 0–2, aggregation, projection, σ = 4, split-conformal thresholds, metrics at the working resolution, cluster bootstrap | same |

No ROI (the published PatchCore has none), so the comparison is with EXP-001, not EXP-004.

## Reading, fixed before the run

- **Image AUROC.** If the mean over the 12 categories lies within 1.5 points of 94.3, our
  implementation reproduces the published number in its setting. If it does not, something
  beyond the three stated settings differs, and the record says which candidates remain.
- **AU-PRO.** If the mean stays within 3 points of EXP-001's 89.4, the stated settings do not
  explain the 10-point gap to 79.7, and the README keeps saying the gap is unexplained. If it
  falls to 82 or below, the settings explain most of the gap and the README says so.
- Anything between is reported as partly explained, with the numbers.
- Decision rates (false-reject and escape at α = 1 % and 5 %) are reported for completeness;
  no claim rests on them.

## Command

```bash
uv run gutteil exp001 --experiment EXP-007 --backbone wrn101 --image-size 224 \
    --coreset-ratio 0.01 --out results/EXP-007.json --scores-csv results/EXP-007/scores.csv \
    --figures-dir data/figures/exp007
```

Run from a clean worktree of `b8b2d08` under the shared heavy-job lock. It ran before EXP-006
(the two Track A jobs swapped places in the queue; no other job was affected).

## Results

12 VisA categories × seeds 0–2, the same splits and test images as EXP-001. 18 minutes of
compute (1,067 s), peak resident memory 4,317 MB, Apple M5 laptop (MPS). Memory banks of 2,744
to 5,676 patches (1 % of the fit patches at 224 px).

**Means over the 12 categories**, with 95 % cluster-bootstrap intervals where the results file
has them:

| Setting | Image AUROC | AU-PRO (30 % FPR) | Pixel AUROC | Pixel AP |
|---|---|---|---|---|
| EXP-001: WRN-50, 256 px, 10 % coreset | 92.0 [91.0, 93.1] | 89.4 | 98.4 | 39.9 |
| **EXP-007: WRN-101, 224 px, 1 % coreset** | **91.8** [90.7, 92.8] | **85.2** | 97.9 | 38.5 |
| Batzner et al., Tables 10 and 12 (WRN-101, 224 px, 1 %, no crop) | 94.3 | 79.7 | — | — |

Paired on the same test images (`scripts/paired_runs.py`, identical bootstrap resamples for
both runs): image AUROC EXP-007 − EXP-001 = **−0.22 points [−0.92, +0.51]**. AU-PRO falls in
all 12 categories, by 0.6 to 14.1 points.

**Per category**, largest AUROC loss first:

| Category | Image AUROC, EXP-001 | Image AUROC, EXP-007 | Paired difference (points) | AU-PRO, EXP-001 | AU-PRO, EXP-007 |
|---|---|---|---|---|---|
| macaroni1 | 0.903 | 0.869 | −3.4 [−6.0, −0.9] | 90.0 | 86.5 |
| pcb3 | 0.960 | 0.948 | −1.2 [−2.5, +0.2] | 86.4 | 83.7 |
| chewinggum | 0.996 | 0.986 | −1.0 [−2.6, +0.1] | 85.4 | 80.8 |
| pcb1 | 0.970 | 0.963 | −0.7 [−2.2, +0.8] | 93.6 | 91.4 |
| pcb2 | 0.944 | 0.939 | −0.5 [−2.7, +1.5] | 89.3 | 85.7 |
| fryum | 0.937 | 0.932 | −0.5 [−3.0, +2.0] | 85.0 | 79.9 |
| pipe_fryum | 0.997 | 0.995 | −0.2 [−1.0, +0.4] | 94.9 | 93.3 |
| pcb4 | 0.995 | 0.995 | +0.1 [−0.2, +0.4] | 88.5 | 85.2 |
| candle | 0.971 | 0.974 | +0.3 [−0.8, +1.5] | 95.8 | 95.2 |
| cashew | 0.976 | 0.979 | +0.4 [−0.5, +1.4] | 94.9 | 92.9 |
| capsules | 0.750 | 0.759 | +0.9 [−4.1, +6.4] | 82.2 | 68.1 |
| macaroni2 | 0.642 | 0.674 | +3.2 [−1.5, +8.2] | 86.3 | 80.2 |

**Decision rates** (pooled, split-conformal thresholds, not part of the reading):

| Budget α | FRR, EXP-001 | FRR, EXP-007 | Escape, EXP-001 | Escape, EXP-007 |
|---|---|---|---|---|
| 1 % | 1.2 % [0.7, 1.7] | 0.8 % [0.4, 1.3] | 46.1 % [44.1, 48.1] | 50.6 % [48.5, 52.6] |
| 5 % | 5.1 % [3.8, 6.5] | 5.3 % [4.1, 6.6] | 26.7 % [24.6, 28.7] | 28.4 % [26.6, 30.3] |

## Reading (as pre-registered)

- **Image AUROC: not reproduced.** 91.8 is 2.5 points below 94.3, outside the ±1.5 band. Our
  implementation gives the same image AUROC in both settings (paired −0.2 [−0.9, +0.5]), so the
  three stated settings are not what separates us from the published number. Candidates that
  remain, none tested here: PatchCore's image-score re-weighting by the density around the
  nearest memory-bank patch (Roth et al., Eq. 7; we use the plain maximum, [ADR-0004](../adr/0004-own-patchcore-implementation.md)),
  the feature reduction (we average layer-3 channel pairs; the reference implementation pools
  each layer to a target dimension), image normalisation and resizing details, and the number
  of runs behind the published mean.
- **AU-PRO: partly explained.** 85.2 lies between the two pre-registered marks (82 and 86.4): the
  stated settings lower our AU-PRO by 4.2 points, about 40 % of the 9.7-point gap between
  EXP-001 (89.4) and the published 79.7. The other 5.5 points remain unexplained. EXP-003 already
  ruled out the evaluation resolution.
- **Which of the three settings lowers AU-PRO is not separated:** backbone, resolution and
  coreset changed together, as pre-registered. The coarser 28 × 28 patch grid and the ten times
  smaller bank are the likely contributors; capsules, with many small free-floating parts,
  loses most (−14.1).

## Decision

- EXP-001's setting stays the baseline and the edge model keeps WRN-50: WRN-101 at 224 px with
  a 1 % bank gives the same image AUROC and worse localisation, with a trunk (up to layer 3) of
  82.9 M parameters against 24.9 M.
- The README states that Batzner et al.'s setting explains about 4 of the 10 AU-PRO points and
  none of the image-AUROC gap.

## What this does not show

- Which single setting causes the AU-PRO drop (one run changed three settings at once).
- Whether score re-weighting or the feature reduction closes the image-AUROC gap.
- Anything about the part-region pipeline: EXP-007, like the published PatchCore, scores the
  whole image.

## Links

- [EXP-001](EXP-001-patchcore-visa-conformal.md) · [EXP-003](EXP-003-aupro-resolution.md) ·
  [PRIOR_ART](../PRIOR_ART.md) · `scripts/paired_runs.py` · `gutteil exp001 --backbone wrn101`
