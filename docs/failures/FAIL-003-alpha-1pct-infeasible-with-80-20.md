# FAIL-003: An 80/20 fit/calibration split cannot certify a 1 % false-reject rate for half of VisA

- **Date:** 2026-12-17
- **Category:** wrong assumption
- **Severity:** would have produced wrong numbers (an infinite threshold that accepts everything)

## Symptom

The plan suggested splitting VisA's train-good images 80/20 into fit and calibration. Six of
the twelve categories (cashew, chewinggum, fryum, pipe_fryum: 450–453 images; capsules: 542)
would get 90–109 calibration images. Split conformal at α = 1 % needs the order statistic
`k = ⌈(n + 1)(1 − α)⌉ ≤ n`, i.e. **n ≥ 99**. With n = 90, `k = 91 > 90`: no finite threshold
carries the guarantee. A naive implementation returns `+inf`, rejects nothing, reports a 0 %
false-reject rate and a 100 % escape rate, and looks like a model failure.

## How it was detected

Working the rank formula for each category's size while writing `gutteil.calibration`, before
any run. A unit test now covers it.

## Root cause

The 80/20 rule of thumb ignores that the attainable conformal level is quantised in steps of
`1/(n + 1)`.

## Fix

- `split_conformal_threshold` raises `InsufficientCalibrationError` ("α = 0.01 needs at least
  99 calibration images") instead of returning an infinite threshold.
- The split protocol uses `n_cal = max(⌈0.2 · N⌉, 100)` ([ADR-0006](../adr/0006-split-protocol.md)),
  so every category can certify α = 1 %.

## Prevention

- `test_too_few_calibration_images_raises` and
  `test_alpha_one_percent_needs_enough_calibration_images` (end to end).
- The consequence for onboarding is written down: with 30 good images the smallest certifiable
  budget is 1/31 ≈ 3.2 % ([ADR-0005](../adr/0005-split-conformal-threshold.md), [PLAN](../PLAN.md)).
