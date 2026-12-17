# ADR-0005: Set the reject threshold by split-conformal calibration on held-out good parts

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

The plant sets a false-reject budget α ([ADR-0002](0002-decision-at-a-fixed-reject-budget.md)).
The threshold must be set from good parts only (defects are rare and unrepresentative), with
a statement a quality engineer can check, and it must be cheap to redo when the lighting or the
part changes (no retraining).

## Decision

Use **split conformal prediction** on the anomaly scores of `n` good images that the model
never saw (the calibration set, [ADR-0006](0006-split-protocol.md)).

- **Rule.** Sort the calibration scores `s(1) ≤ … ≤ s(n)`, let `k = ⌈(n + 1)(1 − α)⌉` and
  set `τ = s(k)`. Reject a part when its score is strictly above `τ`.
- **Guarantee (marginal).** If calibration scores and the score of a new good part are
  exchangeable, `P(new good part rejected) ≤ α`, over the calibration draw and the part; with
  continuous scores it is also `≥ α − 1/(n + 1)`.
- **Feasibility.** The rule needs `k ≤ n`, i.e. `n ≥ ⌈1/α⌉ − 1`: **99 good images for α = 1 %**,
  19 for α = 5 %. Below that the module raises `InsufficientCalibrationError` instead of
  returning an infinite threshold that would silently accept everything.
- **Calibration-conditional option.** `pac_threshold` picks the smallest `k` with
  `P(Binomial(n, 1 − α) ≥ k) ≤ δ`, which gives `P(FRR > α) ≤ δ` over calibration draws for the
  one threshold that is deployed. It needs more images (230 for α = 1 %, δ = 10 %) and is
  offered for stage 4, where a station keeps one threshold for weeks.

Both guarantees are tested by simulation: 20,000 synthetic calibration draws from three score
distributions, comparing the exact false-reject rate of each threshold with α.

## Alternatives considered

- **Empirical (1 − α) quantile of calibration scores.** Without the `(n + 1)` correction the
  expected false-reject rate is slightly above α. Rejected: the correction is free.
- **Fit a parametric tail (Gaussian, GPD/extreme value) to good scores.** Can extrapolate below
  `1/n`, but the guarantee then rests on a distributional assumption that drifts. Rejected for
  the headline; could be an ablation.
- **Threshold at the maximum good training score.** Training (memory-bank) images score near
  zero by construction, so this rejects far too much. Rejected; it is also the classic leakage
  mistake that the split protocol forbids.
- **Mondrian (class-conditional) conformal per defect type.** Needs defect labels. Not needed
  for an FRR guarantee, which only concerns good parts.

## Consequences

- Positive: a guarantee that holds for any model and any score distribution, given
  exchangeability; recalibration after drift is minutes of scoring, no training.
- Positive: the rule is ten lines of tested code, auditable by a quality engineer.
- Negative: the guarantee is marginal; a single deployed threshold can be unlucky (hence the
  PAC option) and per-category test sets of 50–100 good images measure FRR coarsely.
- Negative: exchangeability breaks under drift (new lamp, new supplier). The guarantee says
  nothing then; detecting the break is the drift monitor's job ([ADR-0015](0015-drift-detection.md)).
- Negative: α = 1 % needs ≥ 99 calibration images per variant, which conflicts with
  "onboard a variant from about 30 good images"; with 30 images the smallest certifiable budget
  is 1/31 ≈ 3.2 % ([FAIL-003](../failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)).

## Links

- `src/gutteil/calibration.py` · `tests/test_calibration.py` · [EVAL_PROTOCOL](../EVAL_PROTOCOL.md)
- Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World* (2005); Angelopoulos &
  Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty
  Quantification" (arXiv:2107.07511); Vovk, "Conditional validity of inductive conformal
  predictors" (ACML 2012) for the calibration-conditional bound.
