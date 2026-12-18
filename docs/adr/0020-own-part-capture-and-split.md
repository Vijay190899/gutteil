# ADR-0020: Own-part captures: lossless PNG, an append-only log, and a split that keeps placements together

- **Status:** Accepted (tool built and tested with fake cameras; not yet run on real camera hardware)
- **Date:** 2026-12-18

## Context

The stage-3 gate is a demo on own parts ([PLAN](../PLAN.md)). That needs a data set the owner
photographs with a webcam. For the false-reject guarantee to mean anything on it:

- the calibration images must be numerous enough to certify α. Split conformal needs
  n ≥ ⌈1/α⌉ − 1; see [FAIL-003](../failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md).
- the calibration images must be exchangeable with future good parts;
- every image must be traceable;
- nothing may leak between fit, calibration and test.

Hand-held captures add two risks VisA does not have. Consecutive frames of one placement are
near-duplicates. Automatic exposure re-adjusts to each part.

## Decision

- **Capture** (`gutteil capture`, OpenCV with a GUI):
  - lossless PNG at the camera's resolution, under `raw/good/` and `raw/defect/<type>/`;
  - a fixed placement square;
  - a brightness and sharpness band measured at session start, with warnings outside it;
  - after the camera settles, an attempt to lock exposure, white balance and focus, with a
    report of what the camera accepted;
  - an append-only `capture_log.jsonl` with camera settings, frame statistics, the file's
    SHA-256, a placement id and the running counts. An undo deletes the file and appends an
    event; it never rewrites the log.
- **Contract** (`gutteil own-split`):
  - only the expected layout;
  - readable 8-bit RGB PNGs, one image size per part;
  - no byte-identical files;
  - every logged file still has its logged hash.
- **Split policy:**
  - every defective image goes to test, and so do `--test-good` good images (50 by default);
  - calibration takes max(⌈0.2 n⌉, n_required(α)) of the remaining good images, with
    n_required = ⌈1/α⌉ − 1 + 1 (100 for 1 %, 20 for 5 %, the floor the VisA split uses);
  - the rest fit the model.
  The split refuses to run when α cannot be certified, and warns below the recommended counts.
- **Placement grouping.** A save whose 64 × 64 thumbnail differs from the previous save's by
  less than 2 grey levels (mean absolute difference) gets the same placement id. The split
  assigns whole placements to one set, seeded.

## Alternatives considered

- **JPEG capture.** Files are smaller, but the format is lossy and the decoder becomes part of
  the score: [EXP-008](../experiments/EXP-008-cpp-runner-parity-latency.md) measures how much
  stb_image and libjpeg-turbo disagree on VisA's JPEGs. Rejected.
- **A random split by frame.** Near-duplicates would land in both fit and calibration. The
  calibration scores would come out optimistically low and the realised false-reject rate
  would exceed α. Rejected.
- **Calibration on the most recent frames** (a time-ordered split). This is closer to
  deployment, but it mixes drift into calibration. Revisit with the drift monitor
  ([ADR-0015](0015-drift-detection.md)).
- **A labelling app instead of keys in the preview window.** It would add a web stack for a
  one-person capture session. Rejected for stage 3; the review UI comes later.

## Consequences

- Positive: the counts a guarantee needs are enforced at split time, not discovered after
  training.
- Positive: every image can be traced to its session, camera settings and hash.
- Negative: PNG files are several times larger than JPEG. They stay under `data/`
  (git-ignored).
- Negative: the placement threshold is a heuristic that has not been tuned on real captures.
- Negative: camera-control locking depends on the camera and backend. The tool reports
  refusals but cannot fix them; on macOS (AVFoundation) few controls are exposed.
- Not yet done: a live run on real hardware. The owner does the first one.

## Links

- `src/gutteil/capture.py` · `src/gutteil/owndata.py` · [runbook](../runbooks/capture.md) ·
  [EVAL_PROTOCOL](../EVAL_PROTOCOL.md)
