# FAIL-014: ONNX Runtime's chunked calibration option calibrates on the last images only

- **Date:** 2026-12-18
- **Category:** tooling (wrong assumption about a library option)
- **Severity:** would have produced wrong numbers

## Symptom

To bound the memory of INT8 calibration before EXP-006, `quantize_int8` was given
`extra_options={"CalibMaxIntermediateOutputs": 8}`, which the documentation describes as
computing the min–max range after every 8 images and merging. With the option, the INT8 graph
differed from the one calibrated on all images at once, and the end-to-end edge test failed
with `ValueError: No data is collected.` when the image count was a multiple of 8.

## How it was detected

The change came with a test that quantises the same tiny model with and without the option and
requires identical graphs (merging minima and maxima is exact, so they must be identical). It
failed before any real run used the option.

## Root cause

In ONNX Runtime 1.32, `MinMaxCalibrater.collect_data` clears its buffer of activations when it
is full **without computing and merging the ranges first**. Only the images after the last
full buffer calibrate the model; with a multiple of the buffer size, none do. On a 5-image
test, all 12 activation scales with a buffer of 2 equal those from calibrating on the fifth
image alone, and 11 of 12 differ from calibrating on all five.

## Fix

The option is not used. `quantize_int8` keeps ONNX Runtime's default (all activations held,
then one range per tensor), which EXP-002 ran within budget; the code says why next to the
call.

## Prevention

`tests/test_edge.py::test_ort_chunked_calibration_still_drops_data` pins the defect: it fails
the day ONNX Runtime merges ranges correctly, and only then may the option be used.
