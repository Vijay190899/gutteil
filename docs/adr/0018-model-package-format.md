# ADR-0018: A model package: ONNX files plus a manifest with preprocessing, thresholds, provenance and checksums

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

[ADR-0009](0009-onnx-interchange-format.md) put the whole scoring path into one ONNX graph and
kept the threshold outside it, so a station can be recalibrated without a new model. That left
open where the threshold lives, and what else a runner needs to reproduce the scores the
threshold was calibrated on. A C++ runner ([ADR-0011](0011-cpp-edge-runner.md)) cannot import
the Python code, so everything it needs must be written down:

- how the camera image becomes the input tensor: decoding, resize filter, scaling, layout;
- which output is the score, and the rule that turns score and τ into a verdict;
- τ for each false-reject budget α, and for each precision: FP32 and INT8 scores differ, so
  [EXP-002](../experiments/EXP-002-onnx-latency-int8.md) calibrated each precision separately;
- where the model came from, and proof that no file changed on the way to the station.

## Decision

A package is a directory:

```text
<package>/
  manifest.json      format "gutteil.package", format_version 1
  model.onnx         FP32 graph (ADR-0009)
  model-int8.onnx    optional: static INT8, convolutions only (ADR-0010)
```

`manifest.json` holds:

- **input and outputs:** the input name, shape `[1, 3, H, W]` and dtype `float32`, and the
  names of the score and anomaly-map outputs.
- **preprocessing:**
  - `decode: rgb8`;
  - `resize: {width, height, method: pillow_bilinear_antialias}`. The method is Pillow's
    bilinear filter as `PIL.Image.resize` applies it to RGB images (Pillow 13,
    `libImaging/Resample.c`): antialiased, 22-bit fixed point, two passes with rounding to
    8 bits between them. It is the resize the training and calibration code has always used
    (`gutteil.data.visa.load_image`).
  - `divide_by`, `mean`, `std`, `layout: NCHW`. For Gutteil, mean 0 and std 1, because the
    ImageNet normalisation is inside the graph.
  - `roi_mask: null`. The field is reserved for packages whose region of interest sits outside
    the graph. Gutteil's ROI, if [EXP-004](../experiments/EXP-004-part-region-roi.md) adopts it,
    is a constant inside the graph, so runners refuse a package that sets the field rather than
    ignore it.
- **precisions:** for `fp32` (and `int8`), the file and one threshold per α: `tau`,
  `n_calibration`, `rank`, `method: split_conformal`, the guarantee and its statement. The
  calibration scores are computed **through the package's own preprocessing and ONNX
  Runtime**, so τ is consistent with what a runner computes, not with the PyTorch path.
- **pipeline:** which scoring pipeline the graph carries. `roi: "in-graph"` is the part-region
  ROI adopted after EXP-004 ([ADR-0021](0021-part-region-roi-in-the-graph.md)): a constant patch mask in the
  scorer, estimated on the fit images, with its rule, parameters and share of patches.
  `roi: "none"` is the EXP-001 baseline (`gutteil package --no-roi`).
- **decision:** reject (*Ausschuss*) if score > τ, as `gutteil.decision.decide` does.
- **provenance:** the code commit, the command, the data fingerprint, the split (seed, fit and
  calibration counts, SHA-256 of the calibration image list), calibration-score summaries, and
  the export check against PyTorch.
- **files:** the SHA-256 and size of every other file. Runners verify all of them before
  loading anything, and reject absolute paths or `..` in file names.

Runners refuse any `format_version` they do not know. A change in meaning bumps the version.
`gutteil package` builds packages; `gutteil.package.load_package` and the C++ runner validate
them.

## Alternatives considered

- **Thresholds as ONNX `metadata_props`.** One file instead of a directory. But a new τ
  rewrites the model file, so its hash and identity change on every recalibration, and a
  runner has to parse ONNX protobuf to read a number. Rejected.
- **Resize inside the graph** (ONNX `Resize` with `antialias`, opset 18). The runner would then
  only decode. Rejected for now: the export uses opset 17, the calibration and evaluation
  pipeline resizes with Pillow, and a graph resize would have to be shown equal to it or every
  threshold recalibrated. Worth revisiting when the input size must follow the camera.
- **MLflow's model format (`MLmodel`).** Needs Python and a YAML reader on the station. Kept
  for the registry ([ADR-0008](0008-mlflow-and-results-json.md)), not for the station
  artefact.
- **A signed archive.** Signatures belong to OTA rollout ([ADR-0013](0013-ota-rollout-policy.md)).
  Checksums now; a signature over the manifest later.

## Consequences

- Positive: any runtime that implements the manifest reproduces the reference scores.
  [EXP-008](../experiments/EXP-008-cpp-runner-parity-latency.md) measures this for the C++
  runner.
- Positive: recalibration ships a new manifest and leaves the model files and their hashes
  untouched.
- Positive: a station can say which file, calibration and code judged a part.
- Negative: the resize algorithm is now part of a contract that two languages implement. A
  change in Pillow's resampling would move the Python side; the bit-exact tests in CI
  (`tests/test_cpp_runner.py`) catch it.
- Negative: JPEG decoding is not part of the contract. Decoders differ (stb_image against
  libjpeg-turbo, measured in EXP-008). Stations should capture lossless images
  ([ADR-0020](0020-own-part-capture-and-split.md)).

## Links

- `src/gutteil/package.py` · `src/gutteil/package_build.py` · `edge/cpp/src/package.cpp` ·
  [ADR-0019](0019-cpp-runner-implementation.md) · [EXP-008](../experiments/EXP-008-cpp-runner-parity-latency.md)
