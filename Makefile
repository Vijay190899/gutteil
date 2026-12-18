# Reproduce everything from a clean checkout. Results land in results/, data in data/ (git-ignored).
.PHONY: setup lint format typecheck test data eval edge figures figures-check all clean-cache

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

figures:          ## charts in assets/ from the committed results files (CI checks they are fresh)
	uv run gutteil figures

figures-check:
	uv run gutteil figures --check

all: lint test data eval edge figures

clean-cache:      ## drop resumable per-category checkpoints (forces a full re-run)
	rm -rf data/cache
