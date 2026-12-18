# FAIL-002: Greedy coreset at 15 ms per step would have taken 5 hours for one experiment

- **Date:** 2026-12-17
- **Category:** performance
- **Severity:** blocked work (EXP-001 would not have fitted in the session)

## Symptom

A benchmark of the k-center greedy step on 737,000 projected patches (the fit set of a
900-image category) on MPS measured **15.3 ms per step** in float32 and 8.1 ms in float16.
A 10 % coreset needs about 74,000 steps per category and seed: about 19 minutes each, roughly
11 hours for 12 categories × 3 seeds.

## How it was detected

A micro-benchmark before writing the pipeline, now committed as
[`scripts/bench_coreset.py`](../../scripts/bench_coreset.py) (`uv run python scripts/bench_coreset.py`).

## Root cause

The first version computed `((x - c) ** 2).sum(1)` for every step. That materialises an
N × 128 temporary and reads the matrix several times; the step is memory-bandwidth bound.

## Fix

Use the expansion `|x − c|² = |x|² + |c|² − 2 x·c` with `|x|²` precomputed once, so each step is a
single matrix–vector product, and store the projection in float16 (centred first, so the
squared norms stay small enough for float16 precision). Measured with the committed script on
737,000 rows (2026-12-18, MPS otherwise idle):

| Device | Storage | Naive difference | Matrix-vector form |
|---|---|---|---|
| MPS | float32 | 14.74 ms | 3.43 ms |
| MPS | float16 | 7.49 ms | **2.04 ms** |
| CPU | float32 | 17.40 ms | 5.20 ms |

The first prototype measured 15.3 / 8.1 / 3.5 / 2.1 ms for the MPS cells, within noise of these. The final greedy selection is
identical to a NumPy reference step for step (`tests/test_patchcore.py`).

## Prevention

- `test_greedy_select_matches_reference_without_projection` guards correctness of the fast
  path.
- Per-step timings are logged as `coreset_s` per (category, seed) in MLflow and in
  `results/EXP-001.json`, so a regression shows up in the next run.
