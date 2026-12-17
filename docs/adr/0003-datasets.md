# ADR-0003: Datasets: VisA first, MVTec AD 2 for lighting robustness, own captures for the demo

- **Status:** Accepted (VisA in use; MVTec AD 2 and own captures are planned for stages 3–4)
- **Date:** 2026-12-17

## Context

The project needs (a) a public benchmark with pixel masks so results can be compared with the
literature, (b) data with lighting variation to show the threshold breaking under drift and
the monitor catching it, and (c) images of a real part for an end-to-end demo. Licences matter:
the code is MIT and should be usable by a company.

## Decision

1. **VisA** (Zou et al., ECCV 2022; 10,821 images of 12 objects, pixel masks, CC BY 4.0) is the
   main development set. We use the official 1-class split (`split_csv/1cls.csv`, pinned to
   spot-diff commit `6dbf63c`) and record SHA-256 fingerprints of the archive and the split file.
2. **MVTec AD 2** (CC BY-NC-SA 4.0) is reserved for robustness and lighting drift in stage 4.
   Its test labels are withheld and scored by MVTec's server, so it is not used for model
   selection.
3. **Own captures** (300–1,000 images of one real part under a fixed lamp, then deliberately
   changed light) drive the live demo and the recorded drift incident.
4. **MVTec LOCO AD** (logical anomalies) is a stretch goal only.

## Alternatives considered

- **MVTec AD (2019) as the main set.** Saturated (published image AUROC above 99 %) and
  non-commercial. Rejected as primary; it adds little that VisA does not.
- **Real-IAD or other large industrial sets.** Larger, but licence terms and download
  logistics are less clear. Deferred.
- **Only own captures.** No comparison with the literature, no pixel masks at scale.
  Rejected.

## Consequences

- Positive: VisA's CC BY 4.0 licence allows any use with attribution; the NOTICE file carries
  it.
- Positive: VisA is harder than MVTec AD (multiple instances, PCBs), so the escape rate at a
  low reject budget is a real test.
- Negative: VisA has only 50–100 good test images per category, which limits how precisely a
  1 % false-reject rate can be measured per category.
- Negative: MVTec AD 2 results will be non-commercial (CC BY-NC-SA); they are kept separate.

## Links

- [DATA_CARD](../DATA_CARD.md) · [NOTICE](../../NOTICE) · `src/gutteil/data/`
