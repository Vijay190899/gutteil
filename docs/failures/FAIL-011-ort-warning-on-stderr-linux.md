# FAIL-011: On Linux, an ONNX Runtime warning went to stderr ahead of the runner's JSON error line

- **Date:** 2026-12-18
- **Category:** CI (platform difference)
- **Severity:** blocked work: the first run of the new `cpp-runner` CI job failed. No number
  was affected.

## Symptom

The first CI run of the `cpp-runner` job ([run 50376706159](https://github.com/Vijay190899/gutteil/actions/runs/50376706159))
built the runner, passed the C++ unit tests and 23 of 26 parity tests, then failed three
tests of `test_bad_packages_stop_with_exit_2` with:

```text
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

The first line of stderr was not the runner's error line but an ONNX Runtime warning:

```text
[W:onnxruntime:gutteil-runner, device_discovery.cc:95 GetPciBusId] Skipping pci_bus_id for PCI path ...
```

## How it was detected

CI, on the first push of the job. The same tests passed on macOS, where ONNX Runtime does not
run its PCI device discovery.

## Root cause

Two assumptions held only on the Mac:

- The runner created its `Ort::Env` at warning level. On Linux, session creation probes the
  PCI devices and logs a warning on the GitHub runner's virtual hardware.
- The tests read the first stderr line as the runner's JSON error. Only the three tests whose
  bad package still loads a model (input name, output name, input shape) reach session
  creation; the others fail before it, which is why only three failed.

## Fix

- The runner logs ONNX Runtime messages at error level only (`edge/cpp/src/model.cpp`), so
  stderr carries the runner's own JSON errors and real ONNX Runtime errors.
- The tests look for the runner's error line (`{"error": ...}`) wherever it is on stderr, and
  require exactly one.

## Prevention

- The `cpp-runner` CI job runs the error-path tests on Linux on every push; the macOS run
  alone did not catch this.
- Rule for the runner: stdout carries only verdict lines and stderr only JSON errors. Library
  logging stays at error level.
