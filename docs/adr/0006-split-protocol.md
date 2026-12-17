# ADR-0006: Split protocol: fit / calibration / test, with written leakage rules

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

PatchCore memorises its fit images: their patches are in the memory bank and score close to
zero. If the same images also set the threshold, the threshold is far too low and the
false-reject rate explodes. If test images influence any choice, published-style numbers are
optimistic. VisA's 1-class split has train (good only) and test (good and defective).

## Decision

Per category and per seed:

1. **Test** = VisA's official 1-class test split, untouched. Used for metrics only.
2. **Calibration** = `max(⌈0.2 × N_train⌉, 100)` images drawn from VisA's train-good images,
   where `N_train` is the category's train-good count. The floor of 100 keeps α = 1 % feasible
   in every category ([ADR-0005](0005-split-conformal-threshold.md)); for the six categories
   with 450–542 train images it raises the calibration share to 18–22 %.
3. **Fit** = the remaining train-good images. Only these feed the memory bank.

The draw is a seeded permutation of the path-sorted train-good list, with the generator keyed
on `(seed, sha256(category))`, so CSV row order and other categories do not matter. Seeds
0, 1 and 2 are reported. Leakage rules are enforced in code (`check_disjoint`,
`check_content_disjoint`) and listed in [EVAL_PROTOCOL](../EVAL_PROTOCOL.md).

## Alternatives considered

- **Plain 80/20 split.** Leaves 90 calibration images for 450-image categories, which cannot
  certify α = 1 %. Rejected ([FAIL-003](../failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)).
- **Calibrate on a slice of the test split's good images.** Shrinks an already small test set
  and mixes roles. Rejected.
- **Cross-conformal / jackknife+ to use all train images for both roles.** Requires refitting
  the memory bank per fold; the guarantee weakens to `1 − 2α`. Deferred; a possible ablation.

## Consequences

- Positive: calibration scores are honest (images the bank never saw), and the test split stays
  comparable with the literature.
- Positive: three seeds expose how much the calibration draw moves the threshold.
- Negative: the memory bank is fit on 78–82 % of the train images, so literature metrics are
  slightly pessimistic relative to papers that fit on all of them.
- Negative: exchangeability between VisA's train-good and test-good images is assumed, not
  known; EXP-001 tests it indirectly (achieved FRR against α).

## Links

- `src/gutteil/data/splits.py` · `src/gutteil/data/contracts.py` · [EVAL_PROTOCOL](../EVAL_PROTOCOL.md)
