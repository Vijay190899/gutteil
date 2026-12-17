# ADR-0012: Publish verdicts over OPC UA (to the PLC) and MQTT (to MES and monitoring), with per-part traceability

- **Status:** Proposed (stage 3)
- **Date:** 2026-12-17

## Context

German plants run PLCs and MES systems that speak OPC UA; data platforms and dashboards
increasingly use MQTT. Automotive suppliers working to IATF 16949 must be able to say, for any
part, which inspection judged it, with which model and settings.

## Decision (proposed)

- **OPC UA server on the station** (Python `asyncua`) exposing an information model per
  station: `PartId`, `Verdict` (Gutteil/Ausschuss), `Score`, `Threshold`, `Alpha`,
  `ModelVersion`, `CalibrationId`, `Timestamp`, plus `StationState`. The PLC reads the verdict
  within the cycle; a handshake bit confirms receipt.
- **MQTT** (QoS 1, retained station state) publishes the same verdict JSON
  (`gutteil.decision.Verdict.to_dict()`) and a downscaled heatmap reference to
  `plant/<line>/<station>/verdict` for the MES, the review queue and monitoring.
- **Traceability:** every verdict carries part id, model version and calibration id; the station
  buffers verdicts locally (SQLite) while offline and replays them in order.
- Security: OPC UA with Basic256Sha256 and certificates; MQTT over TLS with per-station
  credentials.

## Alternatives considered

- **Digital I/O only (one OK/NOK line).** What many legacy cells do; loses score, model version
  and traceability. Kept as a hardware fallback signal, not the data path.
- **REST/gRPC to the MES.** Not native for PLCs; plants already run OPC UA. Rejected for the PLC
  path.
- **Kafka at the edge.** Too heavy for a station. MQTT bridges to Kafka centrally if needed.

## Consequences

- Positive: speaks the plant's protocols; answers "which model judged part #48213?".
- Negative: OPC UA information modelling and certificate handling add work; no real PLC is
  available, so stage 3 uses a simulated PLC client.

## Links

- `src/gutteil/decision.py` (the verdict record that will be published) · [ARCHITECTURE](../ARCHITECTURE.md)
