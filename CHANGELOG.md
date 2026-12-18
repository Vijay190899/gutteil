# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow the stage they close.

## [Unreleased]

### Added

- Result charts (README and EXP-001) rendered from committed results with `make figures`,
  figure-quality tests and a CI freshness check; Inter vendored under the OFL.

- EXP-001 results: PatchCore + split-conformal thresholds on all 12 VisA categories, three
  seeds; results JSON, per-image scores, failure-case figures, comparison with published numbers.
- README and German README with banner and badges.
- EXP-003: AU-PRO at native resolution for three categories (the AU-PRO gap to the published
  number is not explained by resolution).
- EXP-002 results: ONNX parity, batch-1 latency and static INT8 on the laptop (1 % and 10 %
  memory banks).

- VisA download with SHA-256 pinning, safe extraction and data contracts (`gutteil data`).
- Seeded fit / calibration / test split with a 100-image calibration floor (ADR-0006).
- PatchCore written from the paper: WRN-50 layer2+3, greedy coreset, kNN scoring (ADR-0004).
- Split-conformal thresholds with marginal and calibration-conditional guarantees, with
  simulation tests (ADR-0005).
- Metrics: false-reject and escape rate, image and pixel AUROC, pixel AP, exact AU-PRO;
  cluster bootstrap intervals.
- EXP-001 pipeline with MLflow tracking, results JSON, per-image scores and failure-case
  figures.
- EXP-002 tooling: ONNX export with parity check, batch-1 latency, static INT8.
- Documentation: architecture, 15 ADRs, evaluation protocol, data card, plan, risks, compute,
  prior art, glossary, failure records.
