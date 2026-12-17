# Data card: VisA as used by Gutteil

## Source

| Item | Value |
|---|---|
| Dataset | VisA (Visual Anomaly), Zou et al., "SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation", ECCV 2022 ([arXiv:2207.14315](https://arxiv.org/abs/2207.14315)) |
| Home | <https://github.com/amazon-science/spot-diff> |
| Archive | <https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar> |
| Archive size | 1,929,840,640 bytes |
| Archive SHA-256 | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` |
| Split file | `split_csv/1cls.csv` at spot-diff commit `6dbf63c1f0ac62140e506753e68b4fecb437a5ff` |
| Split file SHA-256 | `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995` (the copy inside the archive is byte-identical) |
| Combined fingerprint | `d0e0cb68fd236138` (first 16 hex digits of SHA-256 over both hashes; stored in every results file) |
| Licence | CC BY 4.0 (`LICENSE-DATASET` in the archive); attribution in [NOTICE](../NOTICE) |
| Retrieved | 2026-12-17 |

`make data` downloads both files, verifies the hashes (a mismatch stops the pipeline with
`ChecksumMismatchError`), extracts the archive with tarfile's `data` filter (no absolute paths,
no `..`, no links out of the target), and runs the contracts below. Data lives under `data/`,
which git ignores.

## Coverage

12 objects in three groups, 10,821 images (9,621 good, 1,200 defective), RGB JPEG, captured by
the authors with a 4,000 × 6,000 sensor and stored at roughly 1,300–1,560 × 960–1,180 pixels:

| Object | Group | Stored size (W × H) | Train good | Test good | Test defective |
|---|---|---|---|---|---|
| candle | multiple instances | 1284 × 1168 | 900 | 100 | 100 |
| capsules | multiple instances | 1500 × 1000 | 542 | 60 | 100 |
| macaroni1 | multiple instances | 1500 × 1000 | 900 | 100 | 100 |
| macaroni2 | multiple instances | 1500 × 1000 | 900 | 100 | 100 |
| pcb1 | complex structure | 1404 × 1070 | 904 | 100 | 100 |
| pcb2 | complex structure | 1404 × 1070 | 901 | 100 | 100 |
| pcb3 | complex structure | 1562 × 960 | 905 | 101 | 100 |
| pcb4 | complex structure | 1358 × 1104 | 904 | 101 | 100 |
| cashew | single instance | 1274 × 1176 | 450 | 50 | 100 |
| chewinggum | single instance | 1342 × 1118 | 453 | 50 | 100 |
| fryum | single instance | 1500 × 1000 | 450 | 50 | 100 |
| pipe_fryum | single instance | 1300 × 1154 | 450 | 50 | 100 |

Stored sizes are those of the first image of each object; sizes within an object were not all
checked. The paper lists 5–20 images per defect type, with surface defects (scratches, dents,
colour spots, cracks) and structural defects (misplaced or missing parts); defects were
produced deliberately by the authors.

## Schema (as used)

`1cls.csv` columns: `object`, `split` (`train`/`test`), `label` (`normal`/`anomaly`), `image`
(relative path), `mask` (relative path, defective images only). Masks are PNG with class ids
(not 0/255); we treat any non-zero value as a defect.

Working representation (`gutteil.data.visa`): RGB uint8 resized to 256 × 256 (bilinear, aspect
ratio not preserved); masks resized with nearest-neighbour interpolation to 256 × 256 and
binarised.

## Contracts checked on ingest

- Column names, split and label values, object names (`read_split_csv`).
- No duplicate paths; path prefix matches the object; `anomaly` rows have a mask and live in
  `Anomaly/`, `normal` rows have no mask and live in `Normal/`; the train split holds good images
  only; every object has train-good, test-good and test-defective images (`check_catalogue`).
- Every listed image and mask exists on disk (`gutteil data`).
- No byte-identical files across the train/test boundary (`check_content_disjoint`); in fact no
  duplicates anywhere among the 10,821 images.
- Per image at load time: shape 256 × 256 × 3 uint8; mask 256 × 256 bool; defective ⇒ non-empty
  mask at 256 × 256, good ⇒ empty mask (`check_image_array`, `check_mask_array`).

## Known gaps and caveats

- **Small good test sets.** 50–101 good test images per object; a 1 % false-reject rate is
  measured as 0 or 1 rejection per object. Pooling is necessary.
- **Staged defects.** Defects were made by hand for the dataset; real production defects may be
  subtler or differently distributed.
- **One camera, controlled light.** No lighting drift, no motion blur, no dirty lens. Drift tests
  need other data ([ADR-0003](adr/0003-datasets.md)).
- **Train/test exchangeability is assumed.** The conformal guarantee needs good test images to
  look like good train images; the dataset documentation does not state how the split was drawn.
- **Downscaling.** At 256 × 256 a 1,500 × 1,000 image shrinks about 5×; very small defects may
  shrink to a few pixels, and the aspect ratio changes.
- **Multiple instances.** Capsules, candles and macaroni contain several items per image; one
  verdict per image is a simplification of how such a station would work.

## Other datasets (not used yet)

| Dataset | Licence | Planned role |
|---|---|---|
| MVTec AD 2 | CC BY-NC-SA 4.0 | lighting robustness, drift (stage 4) |
| MVTec LOCO AD | CC BY-NC-SA 4.0 | logical anomalies (stretch) |
| Own captures | own | live demo, recorded drift incident (stages 3–4) |
