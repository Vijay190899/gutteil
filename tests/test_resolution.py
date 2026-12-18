from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gutteil.data.visa import read_split_csv
from gutteil.features import PatchEmbedder
from gutteil.resolution import native_mask, run_aupro_resolution, upsample
from tests.conftest import SyntheticVisa, TinyTrunk


def test_upsample_shape() -> None:
    out = upsample(np.ones((8, 8), dtype=np.float32), (20, 30))
    assert out.shape == (20, 30)
    assert float(out.mean()) == pytest.approx(1.0)


def test_aupro_resolution_on_synthetic_data(synthetic_visa: SyntheticVisa, tmp_path: Path) -> None:
    out = tmp_path / "EXP-003.json"
    payload = run_aupro_resolution(
        categories=("candle",),
        seed=0,
        coreset_ratio=0.1,
        image_size=32,
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        out_json=out,
        data_fingerprint=None,
        command="pytest",
        bins=2000,
        embedder=PatchEmbedder(TinyTrunk()),
    )
    row = payload["categories"][0]
    assert abs(row["au_pro_256_exact"] - row["au_pro_256_binned"]) < 0.02
    assert 0.0 <= row["au_pro_native_binned"] <= 1.0
    assert json.loads(out.read_text())["meta"]["experiment"] == "EXP-003"
    good = next(s for s in read_split_csv(synthetic_visa.csv) if s.label == 0)
    mask, size = native_mask(synthetic_visa.root, good)
    assert size == (64, 64)
    assert not mask.any()
