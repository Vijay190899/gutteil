#!/usr/bin/env bash
# EXP-010: train the distilled students with PyTorch DDP on Kaggle's 2 x T4, then evaluate them
# exactly like EXP-009. Written for a Kaggle notebook with "GPU T4 x2" and internet on; see
# kaggle/README.md. This script has not been run yet: EXP-010 is planned, not done.
#
# Settings (environment variables, all optional):
#   REF      git branch, tag or commit of github.com/Vijay190899/gutteil to run (default: main)
#   SEEDS    seeds to train and evaluate (default: "0 1 2")
#   EPOCHS   epochs per student (default: 100)
#   BATCH    images per GPU per step (default: 32; global batch = BATCH x NPROC)
#   NPROC    GPUs to use (default: 2)
#   SCRATCH  data, caches and the checkout; not kept by Kaggle (default: /tmp/gutteil)
#   OUT      files to download afterwards; kept by Kaggle (default: /kaggle/working/exp010)
set -euo pipefail

REPO_URL="https://github.com/Vijay190899/gutteil.git"
REF="${REF:-main}"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-32}"
NPROC="${NPROC:-2}"
SCRATCH="${SCRATCH:-/tmp/gutteil}"
OUT="${OUT:-/kaggle/working/exp010}"

step() { printf '\n=== %s (%s)\n' "$1" "$(date -u +%H:%M:%SZ)"; }

step "1/7 preflight: GPUs and Python"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python - "$NPROC" <<'PY'
import sys
import torch
need = int(sys.argv[1])
assert sys.version_info >= (3, 11), f"Python 3.11 or newer needed, found {sys.version}"
assert torch.cuda.is_available(), "no CUDA device: set Accelerator to 'GPU T4 x2'"
n = torch.cuda.device_count()
assert n >= need, f"{n} GPU(s) visible, {need} needed: set Accelerator to 'GPU T4 x2'"
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, {n} x {torch.cuda.get_device_name(0)}")
PY

step "2/7 code at ${REF}"
mkdir -p "$SCRATCH"
rm -rf "$SCRATCH/gutteil"
git clone --quiet "$REPO_URL" "$SCRATCH/gutteil"
cd "$SCRATCH/gutteil"
git checkout --quiet "$REF"
CODE_SHA="$(git rev-parse HEAD)"
echo "commit ${CODE_SHA}"

step "3/7 Python packages (Kaggle's own CUDA build of PyTorch is kept)"
# Only what the image may lack or ship too old; torch and torchvision are not touched.
python -m pip install --quiet --upgrade \
  "numpy>=2.1" "scipy>=1.14" "scikit-learn>=1.5" "pillow>=11.0" \
  "transformers>=4.50" "safetensors>=0.4" "huggingface-hub>=0.30"
export PYTHONPATH="$PWD/src"
export MLFLOW_DISABLE_AGENT_HINT=1
GUTTEIL=(python -m gutteil.cli)

step "4/7 VisA (download about 1.9 GB, SHA-256 check, extract, data contracts)"
mkdir -p "$SCRATCH/data"
ln -sfn "$SCRATCH/data" data
"${GUTTEIL[@]}" data

step "5/7 teacher weights and feature cache (about 8 GB under ${SCRATCH}/data)"
"${GUTTEIL[@]}" distill fetch-teacher
"${GUTTEIL[@]}" distill cache --device cuda --batch-size 64

step "6/7 DDP training: ${NPROC} processes, ${EPOCHS} epochs, global batch $((BATCH * NPROC))"
for seed in $SEEDS; do
  torchrun --standalone --nproc_per_node="$NPROC" -m gutteil.cli distill train \
    --seed "$seed" --epochs "$EPOCHS" --batch-size "$BATCH" --amp --num-workers 4 \
    --device cuda --experiment EXP-010 --out-dir data/students/exp010 --no-mlflow
done

step "7/7 evaluation against EXP-004 (ROI) and EXP-001 (one GPU)"
# shellcheck disable=SC2086  # SEEDS is a space-separated list on purpose
"${GUTTEIL[@]}" distill exp009 --experiment EXP-010 --seeds $SEEDS --teacher-knn-seeds \
  --students-dir data/students/exp010 --out results/EXP-010.json \
  --scores-csv results/EXP-010/scores.csv --latency "" --device cuda --no-mlflow

mkdir -p "$OUT/results/EXP-010" "$OUT/students"
cp results/EXP-010.json "$OUT/results/"
cp results/EXP-010/scores.csv "$OUT/results/EXP-010/"
cp data/students/exp010/train-seed*.json data/students/exp010/student-seed*.pt "$OUT/students/"
(cd "$OUT" && sha256sum results/EXP-010.json results/EXP-010/scores.csv students/* > SHA256SUMS)
echo "${CODE_SHA}" > "$OUT/CODE_SHA"
step "done: download ${OUT} (see kaggle/README.md, 'Bringing the results back')"
