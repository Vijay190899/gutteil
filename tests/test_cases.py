from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from gutteil.cases import choose_cases, export_cases
from gutteil.features import PatchEmbedder
from gutteil.runner import run_evaluation
from tests.conftest import SyntheticVisa, TinyTrunk, make_synthetic_visa


def test_choose_cases_orders_by_rate() -> None:
    res = {
        "figures": ["a_escape_1.png", "b_escape_2.png", "b_false-reject_3.png"],
        "categories": [
            {"category": "a", "alpha_a01": {"escape": {"estimate": 0.2}, "frr": {"estimate": 0.0}}},
            {"category": "b", "alpha_a01": {"escape": {"estimate": 0.9}, "frr": {"estimate": 0.1}}},
        ],
    }
    assert choose_cases(res, per_kind=3) == [
        ("b", "escape", "2"),
        ("a", "escape", "1"),
        ("b", "false-reject", "3"),
    ]


def test_export_cases_reproduces_scores(tmp_path: Path) -> None:
    # A harder synthetic set (faint defects) so that escapes and false rejects exist.
    data: SyntheticVisa = make_synthetic_visa(
        tmp_path / "visa",
        n_test_good=20,
        n_test_bad=20,
        seed=3,
        defect_px=4,
        defect_rgb=(120, 120, 120),
    )
    res = tmp_path / "results"
    run_evaluation(
        experiment="EXP-001",
        categories=("candle",),
        seeds=(0,),
        coreset_ratio=0.02,
        image_size=32,
        device_name="cpu",
        tracking=False,
        out_json=res / "EXP-001.json",
        scores_csv=res / "EXP-001" / "scores.csv",
        figures_dir=res / "figures",
        data_root=data.root,
        split_csv=data.csv,
        data_fingerprint=None,
        command="pytest",
        n_boot=10,
        cache_dir=None,
        embedder=PatchEmbedder(TinyTrunk()),
        min_cal=100,
    )
    manifest = export_cases(
        results_json=res / "EXP-001.json",
        scores_csv=res / "EXP-001" / "scores.csv",
        data_root=data.root,
        split_csv=data.csv,
        out_dir=res / "cases",
        data_fingerprint=None,
        command="pytest",
        embedder=PatchEmbedder(TinyTrunk()),
    )
    assert manifest["cases"], "the synthetic run should produce at least one failure case"
    for case in manifest["cases"]:
        assert case["reproduced"], case
        with Image.open(res / "cases" / f"{case['case']}_map.png") as m:
            assert np.asarray(m).shape == (32, 32)
