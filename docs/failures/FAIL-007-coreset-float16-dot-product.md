# FAIL-007: The coreset step rounds its dot products to float16, but the docstring said float32

- **Date:** 2026-12-17
- **Category:** bug (documentation did not match the arithmetic)
- **Severity:** cosmetic for the numbers; the claim in the docstring was wrong

## Symptom

`greedy_select` stores the projected patches `z` in float16 (the fix for
[FAIL-002](FAIL-002-slow-greedy-coreset.md)). Its docstring said the squared distances use
"float32 accumulation". In fact `z @ z[current]` returns a float16 tensor; only the norms and the
running minimum are float32. Every greedy step therefore picks its next point from distances
carrying float16 rounding.

## How it was detected

An independent review of the numeric code while EXP-001 was running. The reviewer measured on
synthetic patches that the float16 selection departs from exact greedy at step 99 of 1,200
while the covering radius moves by 0.1 %.

## Root cause

The speed fix changed the storage type and the matrix-vector product with it; the docstring was
written for the intended arithmetic, not the actual one.

## Fix

- The docstring now states what the code does and calls the selection an approximation of greedy
  k-center on the projection (commit `0764546`).
- The effect is measured, not assumed, with
  [`scripts/coreset_precision.py`](../../scripts/coreset_precision.py), which runs float16 and
  float32 selections from the same start and compares the covering radius (largest distance from
  any patch to its nearest selected patch, in float32):

| Patches | Selected | First differing step | Overlap of selections | Covering radius, float16 vs float32 |
|---|---|---|---|---|
| synthetic, 40,000 × 1,024, clustered | 800 (2 %) | 27 | 90.0 % | 48.207 vs 48.128 (+0.16 %) |
| VisA cashew fit patches, seed-0 split, 358,400 × 1,024 | 3,584 (1 %) | 40 | 78.0 % | 1.255 vs 1.254 (+0.05 %) |

On real patches the two selections share 78 % of their points and cover the data equally well
(`uv run python scripts/coreset_precision.py --category cashew --ratio 0.01`, 2026-12-18).
The greedy step was kept in float16: a coreset whose covering radius is within a fraction of a
percent of the float32 one serves PatchCore equally (the projection to 128 dimensions is itself a
larger approximation), and float32 storage would cost 1.7× the time.

## Prevention

- `scripts/coreset_precision.py` re-measures the gap whenever the coreset code changes.
- `test_greedy_select_matches_reference_without_projection` still checks the algorithm step for
  step on well-separated data where rounding cannot change the order.
