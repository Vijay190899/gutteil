# ADR-0008: Track runs in MLflow (SQLite) and commit a results JSON per experiment

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Every number in the README must trace back to the run that produced it, with code version,
data version, seed, hardware and command. Later stages need a model registry (champion and
challenger, staged rollout). A tracking server is not available on a laptop, and a database
file cannot be committed.

## Decision

- **MLflow** with a local SQLite backend (`sqlite:///mlflow.db`, git-ignored). One run per
  (category, seed) with parameters, metrics, failure-case figures as artefacts, and tags for
  git SHA, data fingerprint, pipeline run id and device.
- **A committed results file per experiment** (`results/EXP-NNN.json`) holding the same numbers
  plus provenance (git SHA captured at the start of the run, data fingerprint, seeds, hardware,
  wall time, peak memory, exact command), and per-image scores (`results/EXP-001/scores.csv`) so
  thresholds and rates can be recomputed without re-running the model.
- The README and experiment records quote only the committed JSON; the figure is generated from
  it by `make figures`.
- In stage 4 the MLflow **model registry** holds versioned models with aliases (`champion`,
  `challenger`) for the OTA rollout ([ADR-0013](0013-ota-rollout-policy.md)).

## Alternatives considered

- **Weights & Biases / Neptune.** Hosted, account-bound; results would not survive without the
  service. Rejected.
- **JSON only.** Works for results but gives no registry or run browser for later stages.
  Rejected as the only store.
- **DVC experiments.** Good for data versioning (planned for datasets, stage 3) but a weaker run
  browser and registry. Not chosen for tracking.

## Consequences

- Positive: numbers survive without the database; reviewers can diff result files.
- Positive: the same MLflow instance becomes the registry later.
- Negative: two places hold the same numbers; the JSON is the source of truth when they differ.

## Links

- `src/gutteil/tracking.py` · [results index](../results/README.md) ·
  [FAIL-006](../failures/FAIL-006-git-sha-read-at-end-of-run.md)
