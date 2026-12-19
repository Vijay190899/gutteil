# Build log

Dated entries, newest last. Times are UTC.

## 2026-12-17

- **21:50** Read the project plan. Scope of this build: stage 0 (data, contracts, own PatchCore,
  evaluation harness), the calibration half of stage 1, a first ONNX/INT8 benchmark on the
  laptop, and the documentation for the whole target system.
- **21:52** Fetched the spot-diff README and `split_csv/1cls.csv`; pinned the CSV to commit
  `6dbf63c` (SHA-256 `a48557e6…`). Started the 1.93 GB VisA download (about 1 MB/s here).
- **21:55** Looked for published PatchCore numbers on VisA. Found two verifiable sources:
  the VisA paper's Table 6 (WRN-50, image AU-ROC 92.4, pixel AU-ROC 98.4; no AU-PRO, no
  per-category numbers, no resolution or coreset stated) and EfficientAD's Tables 10 and 12
  (PatchCore with WRN-101, 1 % coreset, 224 × 224, no crop: image AU-ROC 94.3, AU-PRO 79.7).
  Both are quoted only with their settings ([PRIOR_ART](PRIOR_ART.md)).
- **22:00** Benchmarked one greedy coreset step on MPS: 15.3 ms for 737,000 patches in the naive
  form, 2.1 ms with the matrix-vector expansion in float16 ([FAIL-002](failures/FAIL-002-slow-greedy-coreset.md)).
  This made a 10 % coreset for 12 categories × 3 seeds fit in about 1.5 hours.
- **22:05** Worked the conformal rank for each category's calibration size: an 80/20 split
  leaves 90 images for six categories, which cannot certify α = 1 %
  ([FAIL-003](failures/FAIL-003-alpha-1pct-infeasible-with-80-20.md)). Calibration floor of 100
  images adopted ([ADR-0006](adr/0006-split-protocol.md)).
- **22:10** Package written: data contracts and splits, PatchCore, calibration (marginal and
  calibration-conditional), metrics with exact AU-PRO, cluster bootstrap, MLflow tracking,
  ONNX/INT8 tooling. 107 tests, 96.7 % coverage. Simulation tests confirm the conformal
  guarantee over 20,000 draws for three score distributions.
- **22:12** Download complete; archive SHA-256 `2eb8690c…` recorded. `make data`: 12,122 tar
  members extracted, 10,821 images present, contracts pass, no byte-identical files anywhere.
- **22:13** Smoke run on pcb1 (1 % coreset, one seed): 1,104 images embedded in 18 s on MPS,
  peak RSS 3.9 GB. Pipeline end to end works.
- **22:14** Caught `.gitignore` hiding `src/gutteil/data/` before the first commit
  ([FAIL-001](failures/FAIL-001-gitignore-hid-data-package.md)) and the results provenance
  reading the git SHA at the end of a run ([FAIL-006](failures/FAIL-006-git-sha-read-at-end-of-run.md)).
- **22:16** First push; CI green on GitHub. Started EXP-001 (12 categories × 3 seeds,
  10 % coreset) at commit `44b03e9`.
- **22:20–** Wrote the ADRs, failure records, evaluation protocol, data card, architecture,
  plan, risks, compute, prior art and glossary while EXP-001 ran. Adopted the owner's README
  and documentation layout (banner, badges, German README, upper-case doc names).
- **22:25** Validated every Mermaid diagram by rendering it with mermaid-cli; one sequence
  diagram failed to parse (a semicolon inside a message) and was fixed before it reached GitHub.
- **22:28** First EXP-001 seeds on candle: at α = 1 % the escape rate moved from 32 % to 69 %
  between seeds. With n = 180 calibration images the α = 1 % threshold is the largest
  calibration score, so one unusual good image sets it.
- **22:36** Independent review of the numeric code (conformal rank, AU-PRO, bootstrap, coreset
  gather, leakage). No high-severity bugs. Fixed the loose expected-FRR property, score CSV
  precision, possible budget-key collisions and the checkpoint hash; documented float16 dot
  products in the coreset step ([FAIL-007](failures/FAIL-007-coreset-float16-dot-product.md))
  and the blur padding mode ([ADR-0004](adr/0004-own-patchcore-implementation.md)).

## 2026-12-18

- **00:57** EXP-001 finished: 36 runs in 101 minutes, peak resident memory 4.7 GB. Pooled
  false-reject rate 1.2 % [0.7, 1.7] at α = 1 % and 5.1 % [3.8, 6.5] at α = 5 %; escape rate 46 %
  and 27 %. Mean image AUROC 92.0 against 92.4 in the VisA paper. pcb1 breaks the guarantee; the
  exact Beta-Binomial tail test traces it to a heavier upper tail of its good test images.
- **01:05** README and German README pushed with the results as tables.
- **01:02** EXP-002 started from a clean worktree of the pushed commit, so its provenance is
  not marked dirty by documentation edits in the main tree.
- **01:12** EXP-002 finished. One ONNX graph reproduces PyTorch to 2 × 10⁻⁶. With a 1 % memory
  bank the laptop CPU needs 34 ms per part in FP32 and 28 ms with INT8 convolutions, at unchanged
  image AUROC; quantising the distance search as well is slower than FP32. The 10 % bank of
  EXP-001 costs 202 ms. Edge devices are not measured yet.
- **01:20** Re-ran the committed coreset benchmark ([FAIL-002](failures/FAIL-002-slow-greedy-coreset.md):
  2.04 ms per step in the float16 matrix-vector form against 14.7 ms naive) and measured the
  float16 greedy selection on real cashew patches ([FAIL-007](failures/FAIL-007-coreset-float16-dot-product.md):
  covering radius within 0.05 % of float32).
- **01:20** Result charts built to a written house style with automated overlap, font-size,
  palette and determinism checks; they wait for review on a local branch before they are pushed.
- **01:40** Chart review asked why our AU-PRO (89.4) is ten points above Batzner et al.'s 79.7.
  EXP-003 rebuilt seed 0 for three categories and scored AU-PRO at native resolution with a
  streaming, histogram-based PRO curve: −1.4 to +2.5 points. The gap is not explained by
  resolution or by the metric's definition; README and EXP-001 now say so.
- **01:48** `gutteil cases` rebuilt the EXP-001 seed-0 models of macaroni2, macaroni1,
  capsules, pcb2 and candle from a clean worktree and saved six failure cases (input, mask,
  map ÷ τ). All six recomputed scores match the stored EXP-001 scores to 10⁻⁴: the pipeline is
  deterministic end to end on MPS.
- **02:00** Six result charts published after two review rounds: a written house style
  (Inter, one type scale, fixed colours), automated checks for overlaps, bounds, font size,
  palette and determinism, and a CI step that fails when a committed chart is stale. Review
  caught a rounding bug that changed printed numbers ([FAIL-008](failures/FAIL-008-svg-rounding-changed-chart-numbers.md)).
- **01:13** Round 2 started (three work streams on one laptop, heavy jobs behind a shared lock).
  EXP-004 pre-registered (`ad68223`): a part-region ROI estimated from good fit images, and the
  criterion for adopting it, both fixed before any test score with the ROI existed.
- **01:19** EXP-004 started; per-category gate (`e1aeb3e`) and the EXP-006 INT8 runner
  committed while it ran. The laptop slept for about 17 hours in the middle; the run resumed
  and the process clock (7,125 s of compute) excludes the sleep.
- **21:08** EXP-004 finished. All pre-registered checks hold: escape rate −1.8 points [−2.2,
  −1.3] at α = 1 % and −2.1 [−2.8, −1.5] at α = 5 %, image AUROC +0.29 points, false-reject rate
  within budget pooled. The ROI is adopted and lives inside the ONNX graph (ADR-0021). Peak
  memory was 5.6 GB against a 5 GB budget ([FAIL-013](failures/FAIL-013-embedding-store-held-twice.md)):
  the embeddings were held twice while being joined; fixed.
- **21:15** Before EXP-006, a memory option of ONNX Runtime's INT8 calibration turned out to
  calibrate on the last images only; an equivalence test caught it before any run used it
  ([FAIL-014](failures/FAIL-014-ort-chunked-calibration-drops-data.md)).
- **21:29** EXP-005 from the EXP-004 scores. At α = 5 % all 12 categories pass the gate with
  split conformal and with PAC (PAC: pooled false-reject rate 3.4 % [2.3, 4.4] for 7 points
  more escapes). At α = 1 % pcb1 fails, and PAC is not available on VisA (230 calibration images
  needed). 8 of pcb1's 10 false rejects peak on hairs, fibres or a smudge beside the board;
  lighting, position, orientation and capture order are ruled out. The gate's power is
  reported with it: with 50–101 good test images it catches only large violations.
- **21:31** A rebase after committing EXP-005 changed the script commit its results named;
  the results were regenerated so that `meta.derived_by` points at a commit on main.
- **21:49** EXP-008 (Track B) finished: on PNG copies of three categories' test images the C++
  runner gives scores identical to the Python reference for all 1,100 image–precision pairs, and
  every verdict agrees; on the original JPEGs the two decoders flip 7 of 2,200 verdicts, all near
  τ. Same model latency as Python on this laptop (30–44 ms at p50), a cold single image
  0.04–0.07 s sooner, 23–32 MB less memory.
- **22:36** Publishing moved to pull requests with a protected main: EXP-008 (#1) and the README
  restructure with the gate chart (#2) merged.

## 2026-12-19

- **00:30** EXP-009 (Track C) finished: the distilled 3.4 M-parameter student, scored like
  PatchCore with the part region on both sides, keeps the false-reject rate (1.1 % [0.6, 1.6] at
  α = 1 %) but lets 81.6 % of defects through against PatchCore's 42.7 %. Stage 1's student gate
  fails; PatchCore stays the edge model. 2.2× faster with the 10 % bank, 3.9× with 1 %.
- **00:47** EXP-007 took the heavy-job lock after Track C's EXP-009 (it ran before EXP-006; both
  are Track A jobs). 18 minutes, peak 4.3 GB.
- **01:05** EXP-007 finished. In Batzner et al.'s setting our PatchCore gives the same image
  AUROC (91.8, paired −0.2 points [−0.9, +0.5] against EXP-001), 2.5 points below their 94.3, and
  an AU-PRO 4.2 points lower (85.2): the setting explains about 40 % of the AU-PRO gap and none of
  the image-AUROC gap. EXP-006 started.
- **01:16** EXP-009 (#4) and EXP-007 (#5) merged; README, README.de and PLAN take Track B's and
  Track C's results.
- **01:43** EXP-006 finished (37 min, peak 5.2 GB, 3 % over budget). INT8 convolutions keep the
  decision on all 12 categories and three seeds: image AUROC +0.10 points [−0.08, +0.27], pooled
  false-reject and escape rates within 0.3 points of FP32 with every paired interval containing
  0. The stage-2 accuracy gate passes. The heat maps are coarser (AU-PRO −1.2, pixel AP 39.9 →
  16.2). The laptop sleeps after this run; nothing heavy is queued.

