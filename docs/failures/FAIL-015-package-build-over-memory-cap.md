# FAIL-015: Package builds went over Track B's 2 GB memory cap, and the peak was in INT8 quantisation, not PyTorch

- **Date:** 2026-12-18
- **Category:** performance (memory)
- **Severity:** broke a coordination rule. The machine was not at risk (no other heavy job was
  running), and no number was affected.

## Symptom

The three package builds of EXP-008 (`gutteil package --category <c> --seed 0 --int8`, commit
`2ce9769`, under the heavy-job lock with nothing else heavy running) peaked above the 2 GB
that Track B may use on the shared laptop. Maximum resident set size from `/usr/bin/time -l`:

| Category | Fit images | Peak RSS |
|---|---|---|
| pcb1 | 723 | 2.29 GB |
| macaroni2 | 720 | 2.02 GB |
| cashew | 350 | 2.29 GB |

An earlier pcb1 build that day, before the ROI step was added and while other tracks' jobs were
running, had peaked at 1.32 GB.

## How it was detected

`/usr/bin/time -l` around every build in the job script, and an RSS monitor on the run that
warned above 1.8 GB.

## Root cause

Two things, found by sampling the build's RSS once a second next to its log events (a pcb1
rebuild, this time while another track's job was running):

- **The peak is the INT8 step.** RSS rose from 0.58 GB to 1.66 GB between writing
  `model.onnx` (21:53:54Z) and writing `model-int8.onnx` (21:54:11Z), and fell back after it.
  ONNX Runtime's static quantisation:
  - runs `quant_pre_process` (shape inference over the 124 MB graph);
  - builds an augmented copy of the graph with ReduceMin/ReduceMax outputs;
  - runs an inference session on that copy over 64 calibration images.
  Several copies of the graph and the session's arena exist at once. The PyTorch backbone
  was still alive as well.
- **RSS depends on memory pressure.** macOS reclaims or compresses pages of a process under
  pressure. A pcb1 build read 1.3 GB on a busy machine (without the ROI step) and 2.3 GB on
  a quiet one (with it). The ROI step adds about 0.14 GB of images, which does not explain the
  gap. The quiet machine was the case that mattered here, because this job held the lock.

## Fix

- The build drops the PyTorch model, the memory bank tensor and the MPS cache before the
  ONNX-only steps (`release_memory` in `gutteil.package_build`). Measured again with the same
  `/usr/bin/time -l` right after EXP-008 (another track's job started 22 s into this build),
  pcb1 peaks at **2.11 GB** (was 2.29 GB). That helps, but not enough, because the
  quantisation step dominates.
- Every package now records its build's peak RSS in `provenance.build_peak_rss_mb`, so the
  number travels with the artefact.

## Prevention

- Known residual: an INT8 package build of a 720-image category still needed 2.11 GB in the
  measurement above. Ways to bring it under 2 GB, not done:
  - run the quantisation in a child process that starts from the FP32 file, so the parent's
    PyTorch and allocator memory are not part of the peak;
  - skip `quant_pre_process` shape inference, which needs a separate accuracy check.
- Rule for this repository: memory caps are checked with `/usr/bin/time -l` on a quiet
  machine, because a reading taken while other jobs run understates the peak.
