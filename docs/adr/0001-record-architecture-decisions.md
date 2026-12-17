# ADR-0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-12-17

## Context

Gutteil is built in stages over several weeks (see [PLAN](../PLAN.md)), and the later stages
(edge runner, OPC UA, over-the-air rollout, distillation) depend on choices made in the first
two. A reader of the repository, including a reviewer who only has ten minutes, should be able
to see *why* the system looks the way it does, which alternatives were weighed, and which
decisions are still open.

## Decision

Every significant decision is recorded as a numbered Architecture Decision Record in
`docs/adr/NNNN-<slug>.md`, following Michael Nygard's format with two additions:

- **Status** is one of *Proposed* (decided in principle for a later stage, not yet built),
  *Accepted* (implemented and in force) or *Superseded by ADR-NNNN*.
- Every ADR lists the **alternatives considered and why they were rejected**, and both
  **positive and negative consequences**.

ADRs are immutable once Accepted: a change of mind is a new ADR that supersedes the old one.
The index lives in [README.md](README.md). Commits that implement a decision name the ADR.

## Alternatives considered

- **Design document only.** One long document drifts and hides when a decision was made.
  Rejected.
- **Decisions in commit messages and pull requests.** Hard to find and impossible to review as a
  set. Rejected.
- **A wiki.** Lives outside the repository and outside review. Rejected.

## Consequences

- Positive: decisions are reviewable, dated and linked to code, experiments and failures.
- Positive: "Proposed" ADRs make the later-stage design explicit without pretending it is built.
- Negative: writing ADRs costs time; small choices are deliberately left out to keep the set
  readable (10–15 records, no filler).

## Links

- [ADR index](README.md) · [PLAN](../PLAN.md) · [ARCHITECTURE](../ARCHITECTURE.md)
