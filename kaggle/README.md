# EXP-010 on Kaggle: DDP training on 2 × T4

> [!IMPORTANT]
> **Not yet run.** Everything here is written and the DDP code path is tested on the CPU with two
> gloo processes (`tests/test_distill_ddp.py`), but the NCCL / CUDA / mixed-precision path has
> never executed. [EXP-010](../docs/experiments/EXP-010-distilled-student-ddp-kaggle.md) stays
> *planned* until someone runs this and commits the results.

> [!WARNING]
> EXP-009 found that the student as designed fails the stage-1 gate on escapes, and its
> validation loss had flattened. Check [EXP-009's decision](../docs/experiments/EXP-009-distilled-student-mps.md#decision)
> before spending GPU quota on this run unchanged.

[EXP-009](../docs/experiments/EXP-009-distilled-student-mps.md) trained the student on one Apple
GPU with a bounded budget. EXP-010 is the planned full run: the same code under
`torchrun --nproc_per_node=2` (PyTorch DDP, NCCL), three seeds, more epochs, float16 mixed
precision, and the same evaluation: student + ROI against PatchCore + ROI (EXP-004), and both
without the ROI (EXP-001).

## What you need

| Item | Why | Where |
|---|---|---|
| A Kaggle account, **phone-verified** | Kaggle only allows GPUs and internet access in notebooks after phone verification | kaggle.com → Settings → Phone verification |
| **Accelerator: GPU T4 x2** | the run uses two GPUs; the script stops at once if it sees fewer | notebook → Settings (right panel) → Accelerator |
| **Internet: On** | downloads the code (GitHub), VisA (AWS) and the DINOv2 weights (Hugging Face) | notebook → Settings → Internet |
| A Kaggle API token (`kaggle.json`) | **only** for the optional command-line route below; the browser route needs none | kaggle.com → Settings → API → Create New Token |

Nothing else: no dataset upload (the script downloads VisA and checks its SHA-256), no secrets.

**Cost: €0.** The run uses Kaggle's free weekly GPU quota; there is no paid tier involved.
Kaggle shows the remaining quota on your profile (about 30 GPU hours a week when this was
written) and stops a GPU session at its run-time limit (12 hours when this was written).

## How long it takes

Not measured: this has never run on a T4. Make a short smoke run first (one seed, one epoch) and
read the per-epoch time from the log lines `epoch_done ... "seconds"`, then size the full run so
that `3 seeds × EPOCHS × seconds per epoch` plus about an hour for download, cache and evaluation
stays well inside one session. For scale: on the Mac, one MPS device trained at the rate recorded
in `results/EXP-009.json` (`training.*.history[].images_per_s`).

## Run it in the browser

1. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → upload
   [`kaggle/exp010.ipynb`](exp010.ipynb).
2. Right panel → **Settings**: Accelerator **GPU T4 x2**, Internet **On**.
3. Smoke run: in the code cell set `SEEDS` to `"0"` and `EPOCHS` to `"1"`, press **Run All**, and
   check that the log reaches `=== done`. Note the epoch time.
4. Full run: set `REF` to the commit SHA you want to record (for example the current `main`),
   `SEEDS` back to `"0 1 2"`, `EPOCHS` to what fits the session, then **Save Version → Save & Run
   All (Commit)**. The committed version runs in the background; you can close the browser.
5. When the version has finished, open it → **Output** → download the `exp010` folder.

## Or push it from the command line

Needs the API token in `~/.kaggle/kaggle.json` (`chmod 600`) and the Kaggle CLI in a virtual
environment (`uv tool run kaggle ...` keeps it out of the project). In an empty folder, copy
`exp010.ipynb` and write `kernel-metadata.json`:

```json
{
  "id": "<your-kaggle-username>/gutteil-exp010",
  "title": "gutteil-exp010",
  "code_file": "exp010.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true
}
```

then `kaggle kernels push -p .`. Open the notebook on kaggle.com and check that the accelerator is
**GPU T4 x2** before it runs (the metadata only says "GPU"); the script's first step prints the
GPUs it sees and stops if there are fewer than two.

## What the script does

[`run_exp010.sh`](run_exp010.sh), in order:

1. **Preflight:** two CUDA GPUs, Python ≥ 3.11.
2. **Code:** clones this repository at `REF` and records the commit.
3. **Packages:** installs or upgrades NumPy, SciPy, scikit-learn, Pillow, `transformers`,
   `safetensors` and `huggingface-hub` with pip; Kaggle's own CUDA build of PyTorch is kept.
4. **Data:** `gutteil data`: VisA archive and split CSV, SHA-256 checks, safe extraction, data
   contracts, the train/test duplicate scan.
5. **Teacher and cache:** `gutteil distill fetch-teacher` (pinned revision, SHA-256 checked),
   `gutteil distill cache --device cuda` (about 8 GB under `/tmp`, not kept by Kaggle).
6. **Training:** for each seed,
   `torchrun --standalone --nproc_per_node=2 -m gutteil.cli distill train --amp --num-workers 4 ...`:
   one process per GPU, NCCL, `DistributedSampler`, per-rank seeding, rank-0 logging and
   checkpoints, per-GPU batch 32 (global 64).
7. **Evaluation:** `gutteil distill exp009 --experiment EXP-010` on one GPU: student + ROI
   against EXP-004's committed PatchCore + ROI scores (the headline pair) and student against
   EXP-001's scores, both for the same seeds. The teacher-kNN reference is skipped (it does not
   depend on the student); latency is not measured on Kaggle.

Output in `/kaggle/working/exp010`: `results/EXP-010.json`, `results/EXP-010/scores.csv`,
`students/train-seed*.json`, `students/student-seed*.pt` (the weights), `SHA256SUMS`, `CODE_SHA`.

## Bringing the results back

```bash
cp exp010/results/EXP-010.json results/
mkdir -p results/EXP-010 && cp exp010/results/EXP-010/scores.csv results/EXP-010/
cp exp010/students/train-seed*.json data/students/exp010/   # weights stay out of git (*.pt)
```

Then fill in [EXP-010](../docs/experiments/EXP-010-distilled-student-ddp-kaggle.md) from the
results file (`meta.git_sha` must equal `CODE_SHA`), set its status to *done*, and commit. Until
then no EXP-010 number may appear anywhere in the repository.

## Known risks of the untested path

- **Package versions.** The script upgrades NumPy to 2.x inside Kaggle's image; if another
  preinstalled package breaks, the run stops at an import and says which.
- **float16 overflow.** The student has no normalisation layers; under autocast an activation
  overflow would show up as `inf`/`nan` losses in the log. `GradScaler` only protects the
  gradients. If it happens, rerun without `--amp` (slower, float32).
- **Disk.** Data, cache and checkout need about 13 GB under `/tmp`.
