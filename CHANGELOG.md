# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow the stage they close.

## [Unreleased]

### Added

- EXP-004: part-region ROI estimated from the good fit images, scored against the baseline on
  the same banks; adopted as the pipeline default and stored inside the ONNX graph (ADR-0021).
- EXP-005: per-category gate (`gutteil.gate`) with an exact exchangeability tail test and its
  power, PAC thresholds alongside split conformal, and the pcb1 diagnosis
  (`scripts/gate_report.py`, `scripts/pcb1_diagnosis.py`).
- EXP-006: INT8 against FP32 on every category and seed, paired (`gutteil exp006`); the stage-2
  accuracy gate passes.
- WideResNet-101 backbone option and an experiment id for the evaluation runner.
- `make roi`, `make gate`, `make int8`.
- EXP-007: PatchCore in Batzner et al.'s setting (WRN-101, 224 px, 1 % coreset), and
  `scripts/paired_runs.py` for paired image-AUROC differences between two runs.
- EXP-008: model package (ONNX with the part region inside, manifest with τ per α and
  precision, checksums), C++17 runner on ONNX Runtime held to the Python reference in CI
  (ADR-0018, ADR-0019).
- Capture tool and placement-grouped split for own parts (`gutteil capture`,
  `gutteil own-split`, ADR-0020).
- EXP-009: DINOv2-distilled 3.4 M-parameter student scored with PatchCore's memory bank; DDP
  training tested on the CPU; Kaggle 2 × T4 runner for EXP-010 (not run) (ADR-0016, ADR-0017).

### Fixed

- Embedding stores are filled in place instead of concatenated, halving their peak memory
  (FAIL-013). ONNX Runtime's chunked calibration option is avoided and pinned by a test
  because it drops data (FAIL-014).

### Added (stage 0 and first stage-1 build)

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
