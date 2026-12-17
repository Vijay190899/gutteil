# ADR-0002: Frame inspection as a decision at a fixed reject budget

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Most anomaly-detection work reports threshold-free ranking metrics (image AUROC, pixel AUROC,
AU-PRO). A production line does not rank parts: it accepts or rejects each one. Two error
types have very different owners and costs:

- **False reject** (a good part is scrapped or sent to rework): costs material and capacity.
  The plant manager sets how many of these they will tolerate, typically 0.5–5 %.
- **Escape** (*Schlupf*: a defective part is accepted): costs a customer complaint, a
  containment action, in automotive possibly an 8D report under IATF 16949.

A high AUROC does not say which operating point is reachable, nor whether a chosen threshold
will hold its false-reject rate on the next batch of parts.

## Decision

The system's output is a **calibrated accept/reject decision at a reject budget α that the
plant sets**. The metric hierarchy, in order:

1. **False-reject rate at the calibrated threshold**, per category and pooled, for
   α ∈ {1 %, 5 %}, with 95 % cluster-bootstrap intervals across ≥ 3 fit/calibration seeds. The
   gate is that it stays at or below α (within its interval).
2. **Escape rate at the same threshold.** This is what the budget buys; it is reported with the
   same intervals and worst categories first.
3. **Image AUROC and pixel AU-PRO (to 30 % FPR)**, only to place the model next to published
   numbers. Pixel AUROC and pixel AP are reported because the VisA paper uses them.
4. **Latency and memory** per device and precision (stage 2).

The decision itself is code (`gutteil.decision.decide`), not a model output: the model
proposes a score, explicit tested code compares it with a calibrated threshold and emits a
traceable verdict (part id, score, threshold, α, model version).

## Alternatives considered

- **Report AUROC/AU-PRO only.** The literature default. It hides the operating point and
  cannot answer "how many good parts will you scrap?". Rejected as the headline; kept as an
  appendix.
- **Fix a threshold for a target escape rate.** Escapes can only be estimated from defective
  examples, which are rare and unrepresentative of future defects. A guarantee on escapes is
  not available from good images alone. Rejected; escapes are measured, not guaranteed.
- **F1-optimal or Youden threshold on the test set.** Uses test labels to set the threshold,
  which is leakage and gives an operating point the plant did not choose. Rejected.

## Consequences

- Positive: the headline number is the one a plant manager asks for, and it carries a
  guarantee ([ADR-0005](0005-split-conformal-threshold.md)).
- Positive: low budgets expose weak models honestly (the escape rate at α = 1 % is large where
  the score distributions overlap).
- Negative: decision rates on 50–100 good test images per category have wide intervals; the
  protocol pools across categories and seeds and says so.
- Negative: the headline is not directly comparable with published tables, so the AUROC/AU-PRO
  appendix stays.

## Links

- [EVAL_PROTOCOL](../EVAL_PROTOCOL.md) · [ADR-0005](0005-split-conformal-threshold.md) ·
  [EXP-001](../experiments/EXP-001-patchcore-visa-conformal.md) · `src/gutteil/decision.py`
