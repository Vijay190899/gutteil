# Reproduce everything from a clean checkout. Results land in results/, data in data/ (git-ignored).
.PHONY: setup lint format typecheck test data eval edge roi gate int8 distill figures figures-check all clean-cache runner runner-test exp008

export MLFLOW_DISABLE_AGENT_HINT := 1

setup:            ## create the virtual environment from uv.lock (Python 3.12)
	uv python install 3.12
	uv sync --frozen

lint:             ## ruff lint + format check + strict mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:             ## unit, property and simulation tests with the coverage floor (85 %)
	uv run pytest --cov=gutteil --cov-report=term-missing

data:             ## download VisA + split CSV, verify SHA-256, extract, run data contracts
	uv run gutteil data

eval:             ## EXP-001: PatchCore + conformal thresholds, 12 categories x 3 seeds
	uv run gutteil exp001

edge:             ## EXP-002: ONNX export, batch-1 latency, static INT8 (this machine only)
	uv run gutteil exp002 --categories pcb1 macaroni2 cashew --coreset-ratio 0.01
	uv run gutteil exp002 --categories pcb1 --coreset-ratio 0.1 --no-int8-all --out results/EXP-002-bank10.json

roi:              ## EXP-004: part-region ROI against the baseline from the same banks, paired (~2 h)
	uv run gutteil exp004

gate:             ## EXP-005: per-category gate verdicts and the pcb1 diagnosis from the EXP-004 scores
	uv run python scripts/gate_report.py results/EXP-004/scores.csv --results results/EXP-004.json \
		--variant roi --out results/EXP-005.json --diagnose pcb1
	uv run python scripts/pcb1_diagnosis.py results/EXP-004/scores.csv --results results/EXP-004.json \
		--variant roi --out results/EXP-005-pcb1.json

int8:             ## EXP-006: INT8 against FP32 on 12 categories x 3 seeds, ROI pipeline, paired
	uv run gutteil exp006 --roi

distill:          ## EXP-009: DINOv2 teacher, feature cache, two students, latency, evaluation (MPS, ~2.5 h)
	uv run gutteil distill fetch-teacher
	uv run gutteil distill cache
	uv run gutteil distill train --seed 0 --epochs 40 --lr 0.003
	uv run gutteil distill train --seed 1 --epochs 40 --lr 0.003
	uv run gutteil distill latency
	uv run gutteil distill exp009

runner:           ## C++ runner: pinned ONNX Runtime (SHA-256 checked), CMake from the uv "cpp" group
	edge/cpp/fetch_onnxruntime.sh
	uv run --group cpp cmake -S edge/cpp -B edge/cpp/build -DCMAKE_BUILD_TYPE=Release
	uv run --group cpp cmake --build edge/cpp/build -j 4

runner-test: runner  ## C++ unit tests, then C++ vs Python parity on a tiny synthetic package
	uv run --group cpp ctest --test-dir edge/cpp/build --output-on-failure
	uv run pytest tests/test_cpp_runner.py -q

exp008: runner    ## EXP-008: C++ runner vs Python ONNX Runtime on VisA, parity and latency
	uv run gutteil exp008 --categories pcb1 macaroni2 cashew

figures:          ## charts in assets/ from the committed results files (CI checks they are fresh)
	uv run gutteil figures

figures-check:
	uv run gutteil figures --check

all: lint test data eval edge figures

clean-cache:      ## drop resumable per-category checkpoints (forces a full re-run)
	rm -rf data/cache
