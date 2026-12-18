# Failure records

Every real failure met while building: bugs, wrong assumptions, leakage, CI breakages,
performance problems. Each record says how it was detected, the root cause, the fix and what
now prevents it. Template: [TEMPLATE.md](TEMPLATE.md).

| ID | Failure | Category | Caught by |
|---|---|---|---|
| [FAIL-001](FAIL-001-gitignore-hid-data-package.md) | `.gitignore` pattern `data/` hid the source package `src/gutteil/data/` | tooling | `git status` before the first commit |
| [FAIL-002](FAIL-002-slow-greedy-coreset.md) | Greedy coreset at 15 ms per step would have taken hours | performance | micro-benchmark |
| [FAIL-003](FAIL-003-alpha-1pct-infeasible-with-80-20.md) | An 80/20 split cannot certify α = 1 % for half of VisA | wrong assumption | working the conformal rank per category |
| [FAIL-004](FAIL-004-log-test-order-dependent.md) | Logging test passed alone, failed in the full suite | test isolation | full coverage run |
| [FAIL-005](FAIL-005-matplotlib-glyph-error.md) | Failure-case figures crashed with "failed to load glyph" | tooling | unit test |
| [FAIL-006](FAIL-006-git-sha-read-at-end-of-run.md) | Results would have recorded the commit current at the end of a long run | provenance | review before the long run |
| [FAIL-007](FAIL-007-coreset-float16-dot-product.md) | The coreset step rounds its dot products to float16; the docstring said float32 | documentation vs arithmetic | independent code review |
| [FAIL-008](FAIL-008-svg-rounding-changed-chart-numbers.md) | Shrinking the chart files rounded the numbers printed in them | bug | visual review of the rendered chart |
| [FAIL-009](FAIL-009-ddp-validation-deadlock.md) | Two-process DDP training hung at the first validation pass (uneven shards through the DDP wrapper) | bug | the 2-process gloo test |
| [FAIL-010](FAIL-010-ort-typeinfo-dangling-shape.md) | The C++ runner rejected valid packages: it read the input shape from a destroyed object | bug | smoke test against the Python reference |
| [FAIL-011](FAIL-011-ort-warning-on-stderr-linux.md) | On Linux an ONNX Runtime warning reached stderr before the runner's JSON error line; three CI tests failed | CI (platform difference) | the new `cpp-runner` CI job |
| [FAIL-012](FAIL-012-portable-sha256-slow-startup.md) | The C++ runner started slower than Python: its portable SHA-256 hashed the model at a sixth of hashlib's speed | performance | dry run of the EXP-008 harness |
| [FAIL-013](FAIL-013-embedding-store-held-twice.md) | EXP-004 peaked at 5.6 GB against a 5 GB budget: the embeddings were held twice while being joined | performance | peak memory in the results file |
| [FAIL-014](FAIL-014-ort-chunked-calibration-drops-data.md) | ONNX Runtime's chunked INT8 calibration option silently calibrates on the last images only | tooling | an equivalence test written with the change |
| [FAIL-015](FAIL-015-package-build-over-memory-cap.md) | Package builds peaked at 2.0–2.3 GB, over Track B's 2 GB cap; the peak is ONNX Runtime's INT8 quantisation step | performance (memory) | `/usr/bin/time -l` in the EXP-008 job |
