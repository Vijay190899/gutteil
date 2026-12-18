# FAIL-008: Shrinking the chart files rounded the numbers printed in them

- **Date:** 2026-12-18
- **Category:** bug
- **Severity:** would have published wrong numbers in a chart

## Symptom

A trade-off chart showed "AUROC 0.99" for pipe_fryum, whose image AUROC is 0.997.

## How it was detected

Looking at the rendered chart during review, against the results file.

## Root cause

To keep the SVGs under 40 KB, `Canvas.save_svg` rounded every decimal number in the file to
two places with one regular expression. That also matched the text content of `<text>`
elements, so printed values lost digits.

## Fix

The rounding now applies only inside attribute values (`="…"`), which hold coordinates and
path data; text content is never touched (`gutteil.style.Canvas.save_svg`).

## Prevention

`tests/test_figures.py` renders every chart from a fixture and from the committed results; a
check that a chart's printed numbers match the results file is the next addition. The review
gate (render at 880 and 1,920 px and compare with the source) stays part of every chart change.
