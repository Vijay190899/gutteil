# ADR-0015: Detect drift on good-part score and embedding statistics, and answer it with recalibration first

- **Status:** Proposed (stage 4)
- **Date:** 2026-12-17

## Context

The conformal guarantee ([ADR-0005](0005-split-conformal-threshold.md)) holds only while good
parts look like the calibration images. A new lamp, a dirty lens or a new material batch breaks
that silently: the false-reject rate climbs (or, worse, scores shrink and escapes climb). Labels
arrive late and sparsely (operator reviews), so drift must be detected without them.

## Decision (proposed)

- **Signals per station, over sliding windows of parts:**
  1. **Score distribution of accepted parts** against the calibration scores: a two-sample
     Kolmogorov–Smirnov test and the exceedance rate above τ against a binomial bound.
  2. **Embedding shift:** mean patch embedding of the part (pooled backbone features), monitored
     with a Mahalanobis distance against calibration statistics, plus maximum mean discrepancy
     on a small sample for confirmation.
  3. **Image statistics** (brightness, contrast, sharpness) as cheap early indicators of lighting
     or focus changes.
- **Alarm rule:** alarm when the exceedance rate's one-sided 99 % binomial lower bound exceeds α,
  or when the embedding distance stays above its 99th calibration percentile for K consecutive
  windows.
- **Response:** (1) recalibrate on fresh good parts confirmed by an operator (minutes, no
  training), roll out the new threshold through shadow ([ADR-0013](0013-ota-rollout-policy.md));
  (2) if recalibration cannot restore the escape rate, queue retraining.
- **Evaluation:** on own captures and MVTec AD 2 lighting variants, report how many parts pass
  before the alarm and the FRR/escape before and after recalibration.

## Alternatives considered

- **Label-based monitoring only.** Labels come too late and only for flagged parts.
- **Population stability index on scores only.** Misses shifts that do not move the score yet.
- **Learned drift detectors.** More moving parts; start with statistics that a quality engineer
  can read.

## Consequences

- Positive: the fast loop (recalibrate) is cheap and testable; the slow loop (retrain) is used
  only when needed.
- Negative: thresholds for the monitor itself need tuning against false alarms; this is measured
  in stage 4.

## Links

- [ARCHITECTURE](../ARCHITECTURE.md) (drift → recalibrate → rollout) · [RISKS](../RISKS.md)
