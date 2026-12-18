# FAIL-012: The C++ runner started slower than the Python one, because it hashed the model in portable code

- **Date:** 2026-12-18
- **Category:** performance
- **Severity:** would have produced a misleading comparison. The runner was correct, but
  EXP-008's start-up numbers would have mostly measured a hash function.

## Symptom

A dry run of the EXP-008 harness on cashew, before the real run, showed the C++ runner
starting **slower** than the Python reference:

- 509 ms against 88 ms from launch to a ready session (FP32 package, one round);
- 0.64 s against 0.34 s for a cold single-image run.

Command: `uv run gutteil exp008 --categories cashew --runs 20 --rounds 1 --no-mlflow --out <scratch>/exp008_dry.json`
at commit `0f55699`. The output was kept out of `results/` because it was a dry run.

One argument for a C++ runner ([ADR-0011](../adr/0011-cpp-edge-runner.md)) is start-up time,
so the result needed an explanation before any number was published.

## How it was detected

A dry run of the harness on the smallest category, before the measured run under the
heavy-job lock.

## Root cause

Both runners check the SHA-256 of every package file before loading
([ADR-0018](../adr/0018-model-package-format.md)): 154 MB for cashew's FP32 and INT8 files.
Python uses `hashlib`, which on this Mac calls a hardware-accelerated SHA-256. The C++ runner
used its own portable implementation. Timed on cashew's 114 MB `model.onnx`, three runs each:

| Implementation | Time |
|---|---|
| C++ portable (`-O3`) | 291–301 ms |
| Python `hashlib` | 45–46 ms |
| C++ with CommonCrypto (the fix) | 59 ms |

The portable hash accounted for most of the C++ start-up.

## Fix

On macOS, `sha256_file` now uses CommonCrypto from the system library, so nothing new is
installed. Elsewhere it keeps the portable implementation. `gutteil-runner --version` reports
which one is in use (`"sha256": "commoncrypto"` or `"portable"`), and EXP-008 records it.

## Prevention

- A unit test checks the system implementation against the portable one on a 3 MB file that
  spans several read chunks. Compiling with `-DGUTTEIL_PORTABLE_SHA256` forces the portable
  path, so both are tested on the Mac. CI on Linux tests the portable one.
- EXP-008 reports start-up time next to model and end-to-end latency, so a regression shows.
- Not fixed on Linux: hashing there is still the portable code, at about 0.4 GB/s. The OS
  crypto library (OpenSSL) or SHA-NI/ARMv8 intrinsics would remove that cost. This is listed
  as a next step in [ADR-0019](../adr/0019-cpp-runner-implementation.md).
