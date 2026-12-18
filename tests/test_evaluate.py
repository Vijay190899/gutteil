from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gutteil.data.visa import read_split_csv
from gutteil.features import PatchEmbedder
from gutteil.runner import outcome_from_dict, outcome_to_dict, run_evaluation
from tests.conftest import SyntheticVisa


@pytest.fixture(scope="module")
def exp_run(
    synthetic_visa: SyntheticVisa, tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, Path]:
    from tests.conftest import TinyTrunk

    out = tmp_path_factory.mktemp("exp")
    payload = run_evaluation(
        experiment="EXP-TEST",
        categories=("candle",),
        seeds=(0, 1),
        coreset_ratio=0.1,
        image_size=64,
        device_name="cpu",
        tracking=True,
        tracking_uri=f"sqlite:///{out / 'mlflow.db'}",
        out_json=out / "EXP-TEST.json",
        scores_csv=out / "scores.csv",
        figures_dir=out / "figures",
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        data_fingerprint={"combined": "abc"},
        command="pytest",
        n_boot=50,
        cache_dir=out / "cache",
        embedder=PatchEmbedder(TinyTrunk()),
        min_cal=20,
        alphas=(0.05, 0.1),
    )
    return payload, out


def test_results_file_structure(exp_run: tuple[dict, Path]) -> None:
    payload, out = exp_run
    on_disk = json.loads((out / "EXP-TEST.json").read_text())
    assert on_disk["meta"]["experiment"] == "EXP-TEST"
    assert on_disk["meta"]["command"] == "pytest"
    assert on_disk["meta"]["seeds"] == [0, 1]
    cat = payload["categories"][0]
    assert cat["n_fit"] == 96
    assert cat["n_cal"] == 24
    assert cat["n_test_good"] == 10
    assert cat["n_test_defective"] == 10
    for tag in ("alpha_a05", "alpha_a10"):
        assert tag in cat
    assert payload["per_seed"][0]["mlflow_run_id"]


def test_synthetic_defects_are_found(exp_run: tuple[dict, Path]) -> None:
    payload, _ = exp_run
    cat = payload["categories"][0]
    assert cat["image_auroc"]["estimate"] > 0.95
    assert cat["au_pro"]["mean"] > 0.5
    frr = cat["alpha_a05"]["frr"]
    assert frr["ci_low"] <= frr["estimate"] <= frr["ci_high"]
    overall = payload["overall"]["alpha_a05"]
    assert overall["frr_micro"]["n"] == 10


def test_scores_csv_and_figures(exp_run: tuple[dict, Path]) -> None:
    payload, out = exp_run
    with (out / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["set"] for r in rows} == {"calibration", "test"}
    assert len(rows) == 2 * (24 + 20)
    assert set(payload["figures"]) == {p.name for p in (out / "figures").glob("*.png")}


def test_checkpoint_roundtrip_and_resume(
    exp_run: tuple[dict, Path], synthetic_visa: SyntheticVisa
) -> None:
    _, out = exp_run
    ckpts = list((out / "cache").glob("candle-*.json"))
    assert len(ckpts) == 1
    raw = json.loads(ckpts[0].read_text())
    co = outcome_from_dict(raw)
    again = outcome_to_dict(co)
    assert again["test_keys"] == raw["test_keys"]
    np.testing.assert_allclose(again["seeds"][0]["test_scores"], raw["seeds"][0]["test_scores"])
    # Second run resumes from the checkpoint and gives identical summaries.
    from tests.conftest import TinyTrunk

    resumed = run_evaluation(
        experiment="EXP-TEST",
        categories=("candle",),
        seeds=(0, 1),
        coreset_ratio=0.1,
        image_size=64,
        device_name="cpu",
        tracking=False,
        out_json=out / "again.json",
        scores_csv=out / "again.csv",
        figures_dir=out / "figures",
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        data_fingerprint=None,
        command="pytest",
        n_boot=50,
        cache_dir=out / "cache",
        samples=read_split_csv(synthetic_visa.csv),
        embedder=PatchEmbedder(TinyTrunk()),
        min_cal=20,
        alphas=(0.05, 0.1),
    )
    first = json.loads((out / "EXP-TEST.json").read_text())
    assert resumed["categories"] == first["categories"]


def test_alpha_one_percent_needs_enough_calibration_images(
    synthetic_visa: SyntheticVisa, tmp_path: Path
) -> None:
    """With 24 calibration images, alpha = 1 % cannot be certified: the run must stop."""
    from gutteil.errors import InsufficientCalibrationError
    from tests.conftest import TinyTrunk

    with pytest.raises(InsufficientCalibrationError, match="at least 99"):
        run_evaluation(
            experiment="EXP-TEST",
            categories=("candle",),
            seeds=(0,),
            coreset_ratio=0.1,
            image_size=64,
            device_name="cpu",
            tracking=False,
            out_json=tmp_path / "x.json",
            scores_csv=tmp_path / "x.csv",
            figures_dir=tmp_path / "fig",
            data_root=synthetic_visa.root,
            split_csv=synthetic_visa.csv,
            data_fingerprint=None,
            command="pytest",
            n_boot=10,
            cache_dir=None,
            embedder=PatchEmbedder(TinyTrunk()),
            min_cal=20,
            alphas=(0.01,),
        )


def test_embed_arrays_fills_one_store_in_order(tiny_embedder: PatchEmbedder) -> None:
    import torch

    from gutteil.evaluate import embed_arrays

    rng = np.random.default_rng(3)
    images = rng.integers(0, 256, size=(7, 64, 64, 3), dtype=np.uint8)
    cpu = torch.device("cpu")
    store, grid = embed_arrays(tiny_embedder, images, 3, cpu)  # batches of 3, 3, 1
    one_by_one = torch.cat(
        [embed_arrays(tiny_embedder, images[i : i + 1], 1, cpu)[0] for i in range(7)]
    )
    assert store.dtype == torch.float16
    assert store.shape == (7, grid[0] * grid[1], tiny_embedder.embed_dim)
    torch.testing.assert_close(store, one_by_one, rtol=0, atol=1e-3)
    with pytest.raises(ValueError, match="no images"):
        embed_arrays(tiny_embedder, images[:0], 3, cpu)
