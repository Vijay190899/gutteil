# ADR-0011: A C++ inference runner with a small Python station agent

- **Status:** Accepted for the runner (built: [ADR-0019](0019-cpp-runner-implementation.md), measured in [EXP-008](../experiments/EXP-008-cpp-runner-parity-latency.md)); the gRPC link and the Python station agent remain Proposed (stage 3)
- **Date:** 2026-12-17

## Context

A station must judge a part within the line's cycle time (for example 1 part per second, or
faster) on €100–250 hardware, keep running when the network drops, and report verdicts to the
PLC. Python with ONNX Runtime is fast enough for a prototype, but its startup time, memory and
GIL make it a weak choice for a long-running hard-real-time-ish loop; C++ is also what many
inspection vendors ship.

## Decision (proposed)

- **Runner (C++17):** loads the ONNX model with ONNX Runtime (CPU), or a TensorRT engine
  (Jetson/RTX) or OpenVINO IR (Intel) built from the same ONNX file; takes frames from the
  camera trigger, resizes, runs inference, returns score and heatmap. No business logic.
- **Agent (Python):** owns the threshold record, the decision code (`gutteil.decision`), OPC UA
  and MQTT output ([ADR-0012](0012-opc-ua-and-mqtt.md)), the local result buffer, drift
  statistics and the OTA client ([ADR-0013](0013-ota-rollout-policy.md)). Runner and agent talk
  over gRPC on localhost.
- **Parity test:** the C++ runner and the Python reference must agree on scores for a fixed image
  set within 1e-4 relative, in CI. *(As built, the CI test is stricter: 1e-5 absolute, identical
  verdicts and bit-identical input tensors; see ADR-0019.)*

## Alternatives considered

- **Python only (ONNX Runtime).** Simplest; acceptable if the measured latency fits the line
  speed. This is the fallback if time runs short, and the README will say so.
- **Rust runner.** Good safety story, weaker TensorRT/OpenVINO bindings. Rejected.
- **Triton Inference Server on the station.** Too heavy for a Raspberry Pi class device.

## Consequences

- Positive: the hot path is small, fast and runtime-agnostic; the agent stays testable Python.
- Negative: two languages, a gRPC contract to version, cross-compilation for ARM.

## Links

- [ARCHITECTURE](../ARCHITECTURE.md) · [PLAN](../PLAN.md) stage 2
