# ADR-0004: Write PatchCore ourselves instead of depending on anomalib

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

The plan called for reference numbers from anomalib's PatchCore. anomalib is a large framework
(Lightning, its own data modules, its own thresholding and post-processing). For this project
the baseline must (a) expose its intermediate tensors to the calibration and export code,
(b) run within about 5–6 GB on a shared 16 GB laptop, (c) export as one ONNX graph, and
(d) be small enough that a reviewer can read it.

## Decision

Implement PatchCore (Roth et al., CVPR 2022) in about 250 lines of PyTorch
(`gutteil.features`, `gutteil.patchcore`):

- **Backbone:** torchvision WideResNet-50-2, ImageNet weights `IMAGENET1K_V1`, cut after
  `layer3`; frozen, eval mode.
- **Patch features:** `layer2` (stride 8) and `layer3` (stride 16), each averaged over a 3×3
  neighbourhood; `layer3` bilinearly upsampled to the `layer2` grid and reduced 1024 → 512
  channels by averaging adjacent pairs; concatenated to 1024 dimensions.
- **Memory bank:** k-center greedy coreset of all fit-set patches, selected on a 128-dimension
  Gaussian random projection stored in float16 (centred to keep float16 precision); 10 % of
  the patches by default.
- **Scoring:** nearest-neighbour Euclidean distance per patch; image score = largest patch
  score; anomaly map = bilinear upsampling to the input size plus a Gaussian blur (σ = 4).
- **Input:** images resized to 256 × 256 without a centre crop (a crop can cut defects at the
  border; see EfficientAD's critique of PatchCore's default crop).
- **Memory discipline:** embeddings kept in float16 on the CPU, one category at a time, fit
  patches projected chunk by chunk so the full fit matrix is never copied.

Correctness is tested against references: the greedy selection matches a NumPy
implementation step for step, distances match `torch.cdist`, the blur matches
`scipy.ndimage.gaussian_filter`, and a synthetic defect is found and localised.

## Alternatives considered

- **anomalib.** Proven and fast to start, but heavy, opinionated about thresholds and
  post-processing, and harder to fit into a custom calibration and export path. Rejected for
  the core; it remains a cross-check option.
- **The official `patchcore-inspection` code.** Research code with FAISS and global state;
  no packaging. Rejected as a dependency; its defaults informed ours.
- **A different baseline (PaDiM, EfficientAD).** PaDiM is weaker on VisA; EfficientAD is the
  basis for the stage-1 student model anyway. PatchCore is the most cited strong baseline.

## Consequences

- Positive: every tensor is ours to calibrate, export and test; no hidden thresholding.
- Positive: the full EXP-001 run (12 categories × 3 seeds) peaked at 4.7 GB resident memory
  (5.0 GB maximum RSS reported by the OS), inside the 5–6 GB budget of the shared laptop. An
  optional cap on the coreset candidate pool (`--max-patches`) exists for higher resolutions.
- Negative: small deviations from the official implementation (channel reduction by pair
  averaging rather than adaptive pooling over flattened 3×3 patches; one random start for the
  greedy search) may shift numbers by a point or so; EXP-001 compares with published results.
- Negative: two further small deviations, found in an independent code review: the coreset
  dot products are rounded to float16 ([FAIL-007](../failures/FAIL-007-coreset-float16-dot-product.md)),
  and the Gaussian blur pads with PyTorch's `reflect` (SciPy's `mirror`) where the reference
  code uses SciPy's default half-sample `reflect`; only the outer 16 pixels of the 256 × 256
  map differ.
- Negative: the WRN-50 ImageNet weights inherit ImageNet's non-commercial terms (NOTICE).

## Links

- [EXP-001](../experiments/EXP-001-patchcore-visa-conformal.md) · [MODEL_CARD](../MODEL_CARD.md) ·
  [FAIL-002](../failures/FAIL-002-slow-greedy-coreset.md) · `src/gutteil/patchcore.py`
