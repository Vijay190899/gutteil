"""The analysis scripts in scripts/ run on a real (synthetic-data) results file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gutteil.features import PatchEmbedder
from gutteil.runner import run_evaluation
from tests.conftest import SyntheticVisa, TinyTrunk

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results(synthetic_visa: SyntheticVisa, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("scripts")
    run_evaluation(
        experiment="EXP-001",
        categories=("candle",),
        seeds=(0, 1),
        coreset_ratio=0.1,
        image_size=64,
        device_name="cpu",
        tracking=False,
        out_json=out / "EXP-001.json",
        scores_csv=out / "scores.csv",
        figures_dir=out / "figures",
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        data_fingerprint={"combined": "abc"},
        command="pytest",
        n_boot=20,
        cache_dir=None,
        embedder=PatchEmbedder(TinyTrunk()),
        min_cal=100,
    )
    return out


def _run(*args: str) -> str:
    proc = subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return proc.stdout


def test_results_tables(results: Path) -> None:
    out = _run("scripts/results_tables.py", str(results / "EXP-001.json"))
    assert "| candle |" in out
    assert "Headline" in out


def test_literature_check(results: Path) -> None:
    out = _run(
        "scripts/literature_check.py", str(results / "EXP-001.json"), str(results / "scores.csv")
    )
    assert "VisA paper, Table 6" in out
    assert "| candle |" in out


def test_exchangeability_and_pac(results: Path) -> None:
    assert "| candle |" in _run("scripts/exchangeability.py", str(results / "scores.csv"))
    pac = _run("scripts/pac_analysis.py", str(results / "scores.csv"), "--alpha", "0.05")
    assert "**pooled**" in pac


def test_derived_results_files(results: Path, tmp_path: Path) -> None:
    import json

    res, scores = str(results / "EXP-001.json"), str(results / "scores.csv")
    _run("scripts/literature_check.py", res, scores, "--out", str(tmp_path / "lit.json"))
    lit = json.loads((tmp_path / "lit.json").read_text())
    assert lit["published"][0]["image_auroc"] == 92.4
    assert len(lit["ours"]["per_category"]["candle"]["image_auroc_seeds"]) == 2
    assert lit["meta"]["derived_by"]["inputs"]["EXP-001.json"]
    _run(
        "scripts/pac_analysis.py", scores, "--results", res, "--curve-out", str(tmp_path / "c.json")
    )
    cal = json.loads((tmp_path / "c.json").read_text())
    assert cal["curve"]["a01"]["n_min"] == 99
    assert cal["curve"]["a01"]["n"][0] == 99
    assert all(
        lo <= mid <= hi
        for lo, mid, hi in zip(
            *(cal["curve"]["a05"][q] for q in ("q05", "q50", "q95")), strict=True
        )
    )
    _run("scripts/tradeoff.py", res, scores, "--out", str(tmp_path / "t.json"))
    tr = json.loads((tmp_path / "t.json").read_text())
    assert [c["role"] for c in tr["categories"]] == ["best", "median", "worst"]
    assert tr["categories"][0]["curve"]["frr"][0] == 1.0  # threshold below every score


def _board(pins: str) -> np.ndarray:
    """A 256 px pcb1-like image: grey background, blue board, light pins above or below."""
    img = np.full((256, 256, 3), 60, dtype=np.uint8)
    img[80:180, 40:210] = (20, 110, 200)
    rows = slice(55, 78) if pins == "up" else slice(182, 205)
    for c in (110, 120, 130, 140):
        img[rows, c : c + 3] = 200
    return img


def test_pcb1_board_orientation() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "pcb1_diagnosis", ROOT / "scripts" / "pcb1_diagnosis.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.board_orientation(_board("up")) == "up"
    assert mod.board_orientation(_board("down")) == "down"
    assert mod.board_orientation(np.rot90(_board("up"), 2).copy()) == "down"
    with pytest.raises(ValueError, match="no blue board"):
        mod.board_orientation(np.full((256, 256, 3), 60, dtype=np.uint8))


def test_paired_runs_of_a_run_with_itself(results: Path, tmp_path: Path) -> None:
    import json

    res, scores = str(results / "EXP-001.json"), str(results / "scores.csv")
    out = tmp_path / "paired.json"
    text = _run(
        "scripts/paired_runs.py",
        scores,
        scores,
        "--results-a",
        res,
        "--results-b",
        res,
        "--n-boot",
        "50",
        "--out",
        str(out),
    )
    assert "| candle |" in text
    report = json.loads(out.read_text())
    diff = report["image_auroc_mean"]["diff"]
    assert diff == {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    assert report["categories"]["candle"]["n_test"] > 0
