# ADR-0013: Over-the-air rollout: shadow, then one canary station, then the fleet, with automatic rollback

- **Status:** Proposed (stage 4)
- **Date:** 2026-12-17

## Context

A new model or threshold can scrap good parts (false-reject spike) or ship defects (escape
spike). Stations must update without a technician on site, and a bad update must undo itself
before it costs a shift's output.

## Decision (proposed)

- **Artefact:** a model version in the MLflow registry ([ADR-0008](0008-mlflow-and-results-json.md))
  bundling the ONNX/engine file, the threshold record (α, n, rank, τ, calibration id) and an
  evaluation report. Promotion requires the evaluation gate: FRR ≤ α within its interval on
  held-out good images, escape rate not worse than the champion's beyond its interval, and
  INT8 parity ([ADR-0010](0010-int8-ptq-before-qat.md)).
- **Stages:**
  1. **Shadow** on all stations: challenger scores every part, champion decides. Compare reject
     rates and score distributions for at least N parts (default 2,000 or one shift).
  2. **Canary:** one station switches to the challenger for one shift.
  3. **Fleet:** remaining stations switch.
- **Automatic rollback:** a station agent reverts to the previous version when its reject rate
  over the last 500 parts exceeds α by more than a binomial upper bound (one-sided, 99 %), or
  when latency p99 exceeds the cycle budget. Rollback is local and does not need the network.
- **Pull, not push:** agents poll for approved versions and verify a signature and SHA-256
  before switching; the previous version stays on disk.
- **Threshold-only updates** (recalibration after drift) go through the same stages but with a
  shorter shadow window.

## Alternatives considered

- **Big-bang deployment.** One bad model hits every station. Rejected.
- **A/B split by part.** Mixes two decision policies on one line, which quality departments
  resist and which complicates traceability. Rejected.
- **Push from a central server.** Fails when stations are offline. Rejected.

## Consequences

- Positive: a bad update is caught in shadow or on one station.
- Negative: shadow mode doubles inference load on the station; the runner must have headroom.

## Links

- [ARCHITECTURE](../ARCHITECTURE.md) (sequence: drift → recalibrate → rollout) · [PLAN](../PLAN.md)
