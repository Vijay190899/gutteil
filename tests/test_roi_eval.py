from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from gutteil.features import PatchEmbedder
from gutteil.roi_eval import adoption_decision, run_roi_experiment
from tests.conftest import SyntheticVisa, TinyTrunk


@pytest.fixture(scope="module")
def roi_run(
    synthetic_visa: SyntheticVisa, tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, Path]:
    out = tmp_path_factory.mktemp("exp004")
    payload = run_roi_experiment(
        categories=("candle",),
        seeds=(0, 1),
        out_json=out / "EXP-004.json",
        scores_csv=out / "scores.csv",
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        data_fingerprint={"combined": "x"},
        command="pytest",
        image_size=64,
        device_name="cpu",
        tracking=True,
        tracking_uri=f"sqlite:///{out / 'm.db'}",
        n_boot=20,
        cache_dir=out / "cache",
        embedder=PatchEmbedder(TinyTrunk()),
    )
    return payload, out


def test_payload_pairs_both_variants(roi_run: tuple[dict, Path]) -> None:
    payload, out = roi_run
    assert set(payload["decision"]["checks"]) >= {"primary_escape_a01_falls"}
    assert isinstance(payload["decision"]["adopt"], bool)
    cat = payload["categories"][0]
    assert 0.0 < cat["roi_coverage_mean"] <= 1.0
    assert cat["base"]["n_cal"] == cat["roi"]["n_cal"] == 100
    assert "escape_micro_diff" in payload["paired"]["alpha_a01"]
    assert payload["per_seed"][0]["mlflow_run_id"]
    assert json.loads((out / "EXP-004.json").read_text())["meta"]["experiment"] == "EXP-004"
    assert set(payload["boundary_cost"]) == {"inside", "partly_outside"}


def test_scores_csv_has_diagnostics(roi_run: tuple[dict, Path]) -> None:
    _, out = roi_run
    with (out / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * (100 + 20)
    test_bad = [r for r in rows if r["set"] == "test" and r["label"] == "1"]
    assert all(r["defect_inside_roi"] != "" for r in test_bad)
    assert all(float(r["score_roi"]) <= float(r["score_base"]) + 1e-6 for r in rows)


def test_checkpoint_resume_gives_same_payload(
    roi_run: tuple[dict, Path], synthetic_visa: SyntheticVisa
) -> None:
    payload, out = roi_run
    again = run_roi_experiment(
        categories=("candle",),
        seeds=(0, 1),
        out_json=out / "again.json",
        scores_csv=out / "again.csv",
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        data_fingerprint=None,
        command="pytest",
        image_size=64,
        device_name="cpu",
        tracking=False,
        n_boot=20,
        cache_dir=out / "cache",
        embedder=PatchEmbedder(TinyTrunk()),
    )
    assert again["paired"] == payload["paired"]
    assert again["decision"] == payload["decision"]


def test_adoption_decision_logic() -> None:
    def iv(lo: float, hi: float) -> dict:
        return {"estimate": (lo + hi) / 2, "ci_low": lo, "ci_high": hi}

    paired = {
        "alpha_a01": {"escape_micro_diff": iv(-0.05, -0.01)},
        "alpha_a05": {"escape_micro_diff": iv(-0.02, 0.005)},
        "image_auroc_mean_diff": {"estimate": 0.001},
    }
    roi_overall = {
        "alpha_a01": {"frr_micro": iv(0.005, 0.02)},
        "alpha_a05": {"frr_micro": iv(0.03, 0.07)},
    }
    assert adoption_decision(paired, roi_overall)["adopt"]
    paired["alpha_a01"]["escape_micro_diff"] = iv(-0.05, 0.01)
    assert not adoption_decision(paired, roi_overall)["adopt"]


def test_gate_report_script(roi_run: tuple[dict, Path], tmp_path: Path) -> None:
    from tests.test_scripts import _run

    _, out = roi_run
    target = tmp_path / "EXP-005.json"
    text = _run(
        "scripts/gate_report.py",
        str(out / "scores.csv"),
        "--results",
        str(out / "EXP-004.json"),
        "--variant",
        "roi",
        "--out",
        str(target),
        "--diagnose",
        "candle",
    )
    assert "| candle | 1 % | marginal |" in text
    report = json.loads(target.read_text())
    entry = report["categories"]["candle"]
    assert "not certifiable" in entry["a01_pac"]["verdict"]["reason"]  # 100 < 230
    assert "frr" in entry["a05_marginal"]
    assert entry["a05_marginal"]["power"]["min_flagged"] >= 1
    assert "power" not in entry["a01_pac"]  # not certifiable: no threshold, no power
    assert report["meta"]["experiment"] == "EXP-005"
    assert "brightness" in report["diagnosis"]["candle"]
