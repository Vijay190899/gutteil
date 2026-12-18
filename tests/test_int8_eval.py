from __future__ import annotations

import csv
from pathlib import Path

from gutteil.features import PatchEmbedder
from gutteil.int8_eval import run_int8_accuracy, stage2_accuracy_gate
from tests.conftest import SyntheticVisa, TinyTrunk


def test_int8_accuracy_end_to_end(synthetic_visa: SyntheticVisa, tmp_path: Path) -> None:
    payload = run_int8_accuracy(
        categories=("candle",),
        seeds=(0, 1),
        use_roi=True,
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        work_dir=tmp_path / "onnx",
        out_json=tmp_path / "e6.json",
        scores_csv=tmp_path / "s.csv",
        data_fingerprint=None,
        command="pytest",
        coreset_ratio=0.1,
        image_size=64,
        n_boot=20,
        n_quant_calibration=4,
        cache_dir=tmp_path / "cache",
        embedder=PatchEmbedder(TinyTrunk()),
    )
    assert set(payload["stage2_gate"]["checks"]) == {
        "auroc_loss_le_1pt",
        "frr_a01_within_budget",
        "frr_a05_within_budget",
    }
    assert payload["config"]["roi"] is True
    assert "escape_micro_diff" in payload["paired_int8_minus_fp32"]["alpha_a01"]
    assert not list((tmp_path / "onnx").glob("*.onnx"))  # graphs are deleted after use
    with (tmp_path / "s.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * (100 + 20)
    again = run_int8_accuracy(
        categories=("candle",),
        seeds=(0, 1),
        use_roi=True,
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        work_dir=tmp_path / "onnx",
        out_json=tmp_path / "e6b.json",
        scores_csv=tmp_path / "s2.csv",
        data_fingerprint=None,
        command="pytest",
        coreset_ratio=0.1,
        image_size=64,
        n_boot=20,
        cache_dir=tmp_path / "cache",
        embedder=PatchEmbedder(TinyTrunk()),
    )
    assert again["paired_int8_minus_fp32"] == payload["paired_int8_minus_fp32"]


def test_stage2_gate_logic() -> None:
    paired = {"image_auroc_mean_diff": {"estimate": -0.002}}
    ok = {
        "alpha_a01": {"frr_micro": {"ci_low": 0.005}},
        "alpha_a05": {"frr_micro": {"ci_low": 0.04}},
    }
    assert stage2_accuracy_gate(paired, ok)["passed"]
    paired["image_auroc_mean_diff"]["estimate"] = -0.02
    assert not stage2_accuracy_gate(paired, ok)["passed"]
