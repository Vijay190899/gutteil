# gutteil-runner (C++)

Judges parts with a Gutteil model package ([ADR-0018](../../docs/adr/0018-model-package-format.md)):
it decodes the image, resizes it exactly as Pillow does, runs the ONNX graph with ONNX Runtime
and applies the calibrated threshold τ for the requested false-reject budget α. Design and
alternatives: [ADR-0011](../../docs/adr/0011-cpp-edge-runner.md),
[ADR-0019](../../docs/adr/0019-cpp-runner-implementation.md). Parity with the Python reference
and latency: [EXP-008](../../docs/experiments/EXP-008-cpp-runner-parity-latency.md).

## Build

Nothing is installed globally. CMake comes from the uv dependency group `cpp`; ONNX Runtime
1.32.0 (the version of the Python wheel) is downloaded into `third_party/` and checked
against a pinned SHA-256. Supported: macOS arm64 and Linux x86-64, each with a C++17
compiler.

```bash
make runner          # fetch_onnxruntime.sh + cmake configure + build
make runner-test     # C++ unit tests, then parity against the Python reference
```

The binary is `edge/cpp/build/gutteil-runner`; it finds `libonnxruntime` through its build
RPATH.

## Use

```bash
uv run gutteil package --category pcb1 --seed 0 --int8   # writes data/packages/pcb1-s0/
R=edge/cpp/build/gutteil-runner
$R --package data/packages/pcb1-s0 --alpha 0.01 part.png              # one or more images
$R --package data/packages/pcb1-s0 --alpha 0.05 --dir frames/         # every PNG/JPEG, by name
$R --package data/packages/pcb1-s0 --alpha 0.01 --precision int8 --bench 100 part.png
```

Options: `--precision fp32|int8` (default fp32), `--threads N` (default: ONNX Runtime's
choice), `--dump-input FILE` (writes the float32 model input of a single image, for parity
checks), `--version`.

One JSON line per part on stdout. This is the actual output for a defective pcb1 test image
with the seed-0 package (built at `2ce9769`, part-region ROI in the graph):

```json
{"id":"000.JPG","score":1.5900647640228271,"tau":1.9492031335830688,"alpha":0.01,"verdict":"gutteil","precision":"fp32","model":"pcb1-s0@6ad2e8356f9b","calibration_n":181,"latency_ms":{"decode":6.761708,"preprocess":1.34775,"inference":135.090333,"total":143.200708}}
```

The defect escapes at α = 1 %: its score is below τ, the largest of 181 calibration scores.
The latency is that of a first call in a fresh process on a laptop busy with another job, and
it includes ONNX Runtime's one-off initialisation. Measured latencies are in EXP-008. The verdict is
`ausschuss` when `score > tau`, otherwise `gutteil`, as in `gutteil.decision`. `--bench`
prints one summary line instead: model-only and end-to-end p50, p95 and mean, start-up time
and peak memory.

The same lines come from the Python reference: `uv run gutteil judge` takes the same options
(except `--dump-input`).

## Errors

| Exit | Code in JSON | Meaning | Behaviour |
|---|---|---|---|
| 2 | `bad_package` | Manifest missing or malformed, unknown `format_version`, checksum mismatch, model inputs or outputs differ from the manifest, `preprocessing.roi_mask` set | Stops before judging anything; JSON on stderr |
| 3 | `bad_input` | An image cannot be read or decoded, or exceeds 50 megapixels | Error line for that part on stdout; the run continues; exit 3 at the end |
| 4 | `runtime_error` | ONNX Runtime failed, or the score is NaN | Error line for that part |
| 64 | `bad_usage` | Wrong command line, unknown α or precision | Message and usage on stderr |

## Layout

```text
edge/cpp/
├── CMakeLists.txt           # targets: gutteil-runner, unit_tests (ctest)
├── fetch_onnxruntime.sh     # pinned ONNX Runtime download, SHA-256 checked
├── src/
│   ├── main.cpp             # command line, modes, JSON lines
│   ├── package.{hpp,cpp}    # manifest validation, checksums, thresholds
│   ├── image.{hpp,cpp}      # stb_image decoding, Pillow-exact bilinear resize, NCHW tensor
│   ├── model.{hpp,cpp}      # ONNX Runtime session
│   ├── json.{hpp,cpp}       # small JSON reader and writer
│   ├── sha256.{hpp,cpp}     # SHA-256
│   └── errors.hpp           # error types and exit codes
├── tests/unit_tests.cpp     # SHA-256 vectors, JSON, resize, tensor layout, manifest checks
├── vendor/stb_image.h       # v2.34, MIT or public domain (see NOTICE)
└── third_party/             # downloaded ONNX Runtime (git-ignored)
```

## Limits

- Only the CPU execution provider. TensorRT and OpenVINO builds are not done.
- JPEG is decoded by stb_image, which differs slightly from Pillow's libjpeg-turbo; EXP-008
  measures by how much. Lossless input (PNG, as `gutteil capture` writes) avoids the issue.
- No Linux aarch64 build yet (Jetson, Raspberry Pi).
- No gRPC interface to a station agent yet. The runner is a command-line program.
