# EXP-007: Does Batzner et al.'s PatchCore setting reproduce their numbers with our implementation?

- **Date:** 2026-12-18
- **Status:** pre-registered (question, setting and reading fixed before the run)
- **Results file:** `results/EXP-007.json` (when run)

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

Run from a clean worktree of a pushed commit, under the shared heavy-job lock, after EXP-006.
Expected about one hour on the M5 laptop.
