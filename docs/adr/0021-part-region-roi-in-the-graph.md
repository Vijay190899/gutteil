# ADR-0021: Score only the part region, with the region stored inside the ONNX graph

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

EXP-001's failure cases showed good parts rejected for specks beside the part. EXP-004 tested
a part-region ROI under a pre-registered rule and criterion: estimated from the good fit images
only, it zeroes patch scores outside the region before the image score is taken. Paired on the
same banks over 12 categories and 3 seeds, the escape rate fell by 1.8 points [1.3, 2.2] at
α = 1 % and by 2.1 points [1.5, 2.8] at α = 5 %, the image AUROC rose by 0.29 points, and the
false-reject rate stayed within budget pooled. All pre-registered checks held.

The region has to reach every runtime: the Python reference, ONNX Runtime on a CPU, the C++
runner ([ADR-0019](0019-cpp-runner-implementation.md)) and later TensorRT and OpenVINO.

## Decision

- The ROI is part of the model. When a model is built, `gutteil.roi.category_roi` estimates the
  region from the fit images (rule and parameters of EXP-004, `RoiConfig` defaults) and
  `patch_mask` turns it into a 32 × 32 patch mask.
- The mask is a buffer of `PatchCoreScorer` and therefore a **constant inside the exported ONNX
  graph**, multiplied into the patch scores before the maximum and the anomaly map. Runners do
  nothing extra; the package manifest's `preprocessing.roi_mask` stays `null`
  ([ADR-0018](0018-model-package-format.md)).
- Calibration scores come from the same graph, so the conformal threshold already includes the
  ROI.
- A category whose fit images give no separable foreground falls back to the whole image.

## Alternatives considered

- **ROI as an image or mask file in the package, applied by the runner.** Every runtime would
  need the same masking code, and a runner bug would silently change the threshold's meaning.
  Rejected; the manifest field stays reserved for packages built elsewhere.
- **Crop to the ROI's bounding box before the backbone.** Changes the input geometry per
  category and the backbone's receptive fields near the crop; not what EXP-004 measured.
- **Fixture region drawn by hand at the station.** The right answer for a real station with a
  fixture (stage 3); it would replace the estimated mask with a drawn one, through the same
  buffer.

## Consequences

- Positive: fewer escapes at the same false-reject budget, at no latency cost (one
  element-wise multiply on a 32 × 32 grid).
- Negative: a defect entirely outside the estimated region cannot be detected. EXP-004 found
  2 % of defect masks touching the outside and no change in their escape status; a station must
  still check that parts sit where the fit images put them (drift monitor,
  [ADR-0015](0015-drift-detection.md)).
- Negative: the false-reject rate at α = 5 % rose by 0.6 points [−0.1, +1.2] pooled; EXP-005
  checks the per-category gate on this pipeline.

## Links

- `src/gutteil/roi.py` · `src/gutteil/patchcore.py` (`PatchCoreScorer(roi=...)`) ·
  [EXP-004](../experiments/EXP-004-part-region-roi.md) ·
  [ADR-0009](0009-onnx-interchange-format.md) · [ADR-0018](0018-model-package-format.md)
