# FAIL-013: EXP-004 peaked at 5.6 GB against a 5 GB budget; the embeddings were held twice

- **Date:** 2026-12-18
- **Category:** performance
- **Severity:** blocked work (a memory budget shared with two other jobs on a 16 GB laptop)

## Symptom

EXP-004 finished correctly, but `/usr/bin/time -l` and the results file both report a peak
resident set of 5,614 MB. The run's budget was 5 GB, set so that three work streams can share
the laptop.

## How it was detected

The peak memory recorded in every results file (`meta.peak_rss_mb`), read when the run
finished.

## Root cause

`embed_samples` and `embed_arrays` collected the per-batch float16 embeddings in a list and
joined them with `torch.cat` at the end. For a moment both the list and the joined tensor were
alive. In EXP-004 the fit and calibration images of one category (900 images × 1,024 patches ×
1,024 dimensions × 2 bytes ≈ 1.9 GB) were therefore held twice, on top of the backbone, the
memory bank search and the decoded images.

## Fix

Both functions now allocate the store once, after the first batch shows its shape, and copy
each batch into place (`gutteil.evaluate._fill`). The values are the same; one copy is gone
(≈ 1.9 GB for EXP-004, ≈ 1.5 GB for 720 fit images).

## Prevention

`tests/test_evaluate.py::test_embed_arrays_fills_one_store_in_order` checks the store against
embedding the images one by one, with a batch size that does not divide the image count. Every
run still records its peak memory, and heavy runs are started under `/usr/bin/time -l`.
