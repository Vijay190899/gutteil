# FAIL-010: The C++ runner rejected valid packages because it read a shape from a destroyed object

- **Date:** 2026-12-18
- **Category:** bug (C++ object lifetime)
- **Severity:** blocked work. It failed loudly; no wrong number was produced.

## Symptom

The first run of `gutteil-runner` on a freshly built package stopped with exit code 2:

```text
{"error":"bad_package","message":"model input shape or type differs from the manifest"}
```

The same package loaded in the Python reference, and its model input was `[1, 3, 64, 64]`, as
the manifest said.

## How it was detected

A smoke test before any test was written: build a tiny package on synthetic VisA, run the C++
runner and `gutteil judge` on the same images and compare.

## Root cause

```cpp
auto info = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
```

`GetInputTypeInfo` returns an owning `Ort::TypeInfo` temporary.
`GetTensorTypeAndShapeInfo()` returns a non-owning view into it. The temporary is destroyed at
the end of the statement, so `info.GetShape()` then read freed memory. The check compared
garbage with the manifest and failed.

## Fix

Keep the `Ort::TypeInfo` in a named variable for as long as the view is used
(`edge/cpp/src/model.cpp`).

## Prevention

- `tests/test_cpp_runner.py` builds a real package and runs the binary in every CI run (job
  `cpp-runner`). A package that a correct runner must accept is accepted, and five deliberately
  broken manifests are rejected with the right message. One of them changes the input size,
  so the shape check is tested in both directions.
- The rule for the ONNX Runtime C++ API in this repository: `Const*` and `Unowned*` views are
  never taken from a temporary.
