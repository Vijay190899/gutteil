# FAIL-005: Failure-case figures crashed with "failed to load glyph" on macOS

- **Date:** 2026-12-17
- **Category:** tooling
- **Severity:** blocked work (the evaluation run saves figures; it would have crashed mid-run)

## Symptom

`save_case_png` raised `RuntimeError: failed to load glyph` from matplotlib's Agg backend,
after a series of `findfont: Font family 'Inter' not found` warnings.

## How it was detected

`tests/test_decision_logs_tracking.py::test_case_png`.

## Root cause

The font list `["Inter", "Segoe UI", "Helvetica", "Arial", ...]` fell through to the system
Helvetica (a `.ttc` collection) on macOS, from which the Agg renderer could not load a glyph.

## Fix

Matplotlib renders and measures text with its bundled DejaVu Sans; for the SVG results figure
the font name is rewritten afterwards to the same stack as the banner, so browsers use the
system sans.

## Prevention

`test_case_png` and `test_results_figure` run in CI on Linux and locally on macOS.
