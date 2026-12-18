# ADR-0019: How the C++ runner is built: pinned ONNX Runtime, stb_image, a port of Pillow's resize, JSON lines

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

[ADR-0011](0011-cpp-edge-runner.md) decided to run inference in C++ and keep the station logic
in Python. This record says how the runner is built and how it is held to the Python
reference. Constraints:

- no global installs on the build machine;
- the same results in CI on Linux and on the Mac;
- few dependencies to audit;
- scores equal to the Python ONNX Runtime reference on identical pixels.

## Decision

- **Language and build.** C++17 and CMake. CMake comes from the PyPI `cmake` package in the uv
  dependency group `cpp`, project-local (`make runner`).
- **ONNX Runtime.** The prebuilt C/C++ release **1.32.0**, the same version as the Python wheel
  in `uv.lock`, for osx-arm64 and linux-x64. `edge/cpp/fetch_onnxruntime.sh` downloads it from
  the GitHub release, checks a pinned SHA-256 (the digests GitHub publishes for the release
  assets) and extracts it into the git-ignored `edge/cpp/third_party/`. CPU execution
  provider, all graph optimisations, ONNX Runtime's default thread count. The Python reference
  uses the same settings.
- **Image decoding.** `stb_image.h` v2.34 (MIT or public domain), vendored in `edge/cpp/vendor/`
  and credited in NOTICE. Only the PNG and JPEG decoders are compiled.
- **Resize.** A line-by-line port of Pillow's bilinear resample
  ([ADR-0018](0018-model-package-format.md)), compiled with `-ffp-contract=off` so the
  floating-point steps match. CI checks the model input tensor bit for bit against Pillow
  for downscaling, upscaling, one-axis and tall images (the tall ones take Pillow's
  vertical-first path).
- **No other dependencies.** A small JSON reader for the manifest (RFC 8259, duplicate keys
  rejected) and a SHA-256 implementation, both covered by unit tests (`ctest`). On macOS,
  file hashing uses CommonCrypto from the system library. The portable code hashed at about a
  sixth of the speed of Python's `hashlib`
  ([FAIL-012](../failures/FAIL-012-portable-sha256-slow-startup.md)).
- **Interface.** A command line with three modes: one or more images, `--dir`, and `--bench`.
  It prints one JSON line per part: `id`, `score`, `tau`, `alpha`, `verdict`
  (`gutteil`/`ausschuss`), `precision`, `model` (package name and model hash prefix),
  `calibration_n` and `latency_ms` (decode, preprocess, inference, total). The verdict rule is
  `score > tau`, as in `gutteil.decision`.
- **Errors.** Typed errors with exit codes:
  - 2: bad package. The runner stops before judging anything.
  - 3: bad input. An error line is printed for that part and the run continues.
  - 4: runtime error.
  - 64: wrong command line.
- **Reference.** `gutteil judge` prints the same JSON lines from Python (Pillow, NumPy, ONNX
  Runtime). It is the parity reference, and also the Python-only fallback ADR-0011 names.
- **Parity in CI.** A separate job builds the runner on Ubuntu, runs the C++ unit tests, exports
  a tiny synthetic model, packages it and requires scores within 1e-5 of the Python reference,
  identical verdicts and bit-identical input tensors. No VisA data and no pretrained weights
  are involved.

## Alternatives considered

- **libjpeg-turbo and libpng instead of stb_image**, to match Pillow's JPEG decoding exactly.
  This needs two more native dependencies and couples the runner to the libjpeg-turbo build
  inside Pillow's wheels. Rejected while stations capture PNG; revisit for cameras that only
  deliver JPEG.
- **OpenCV in the runner.** Too large a dependency, and `cv::resize` is not Pillow's filter,
  so every threshold would have to be recalibrated against it. Rejected.
- **nlohmann/json.** A 25,000-line header for reading one small file. Rejected.
- **Building ONNX Runtime from source.** Hours of build time for no gain at this stage.
  Rejected.
- **Python-only station.** Kept as the fallback and the reference. EXP-008 measures what C++
  buys.

## Consequences

- Positive: inference on the station needs no Python, and startup time and memory are
  measured ([EXP-008](../experiments/EXP-008-cpp-runner-parity-latency.md)).
- Positive: parity is enforced on every push, on Linux.
- Negative: two implementations of the preprocessing must stay identical. Tests enforce it.
- Negative: stb_image is not hardened against hostile files (see its own security note). The
  station decodes its own camera frames, never files uploaded by others.
- Negative: on Linux the package checksums still use the portable SHA-256 (about 0.4 GB/s),
  which adds a few hundred milliseconds of start-up per 100 MB of model. Next step: the OS
  crypto library or SHA-NI/ARMv8 intrinsics.
- Negative: only two platforms are pinned. Linux aarch64 (Jetson, Raspberry Pi) needs a third
  tarball and has not been built.
- Not built: the gRPC link to the station agent and TensorRT or OpenVINO backends
  ([ADR-0011](0011-cpp-edge-runner.md)).

## Links

- `edge/cpp/` · `edge/cpp/README.md` · `tests/test_cpp_runner.py` · `.github/workflows/ci.yml`
  (job `cpp-runner`) · [FAIL-010](../failures/FAIL-010-ort-typeinfo-dangling-shape.md)
