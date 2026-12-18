from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gutteil.edge import (
    GoodImageReader,
    cpu_session,
    export_onnx,
    latency_ms,
    quantize_int8,
    run_edge_benchmark,
)
from gutteil.features import PatchEmbedder
from gutteil.patchcore import PatchCoreModel, PatchCoreScorer
from tests.conftest import SyntheticVisa, TinyTrunk


@pytest.fixture
def tiny_model() -> PatchCoreModel:
    torch.manual_seed(0)
    emb = PatchEmbedder(TinyTrunk())
    with torch.no_grad():
        feats = emb(torch.rand(4, 3, 64, 64))
    bank = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])[::3]
    return PatchCoreModel(emb, PatchCoreScorer(bank, image_size=64)).eval()


def test_export_matches_pytorch(tiny_model: PatchCoreModel, tmp_path: Path) -> None:
    path = export_onnx(tiny_model, tmp_path / "m.onnx", 64)
    sess = cpu_session(path, threads=1)
    x = np.random.default_rng(0).random((1, 3, 64, 64), dtype=np.float32)
    score, amap = sess.run(None, {"image": x})
    with torch.no_grad():
        ref_score, ref_map = tiny_model(torch.from_numpy(x))
    np.testing.assert_allclose(score, ref_score.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(amap, ref_map.numpy(), rtol=1e-4, atol=1e-5)


def test_export_with_part_region_matches_pytorch(tmp_path: Path) -> None:
    """The ROI is a constant inside the graph (ADR-0021): ONNX and PyTorch agree with it."""
    torch.manual_seed(0)
    emb = PatchEmbedder(TinyTrunk())
    with torch.no_grad():
        feats = emb(torch.rand(4, 3, 64, 64))
    bank = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])[::3]
    h, w = feats.shape[2], feats.shape[3]
    roi = torch.zeros(h, w)
    roi[1:-1, 2:-2] = 1.0
    model = PatchCoreModel(emb, PatchCoreScorer(bank, image_size=64, roi=roi)).eval()
    path = export_onnx(model, tmp_path / "roi.onnx", 64)
    x = np.random.default_rng(3).random((1, 3, 64, 64), dtype=np.float32)
    score, amap = cpu_session(path, threads=1).run(None, {"image": x})
    with torch.no_grad():
        ref_score, ref_map = model(torch.from_numpy(x))
        free_score, _ = PatchCoreModel(emb, PatchCoreScorer(bank, image_size=64)).eval()(
            torch.from_numpy(x)
        )
    np.testing.assert_allclose(score, ref_score.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(amap, ref_map.numpy(), rtol=1e-4, atol=1e-5)
    assert float(score[0]) <= float(free_score[0]) + 1e-6  # masking can only lower the maximum


def test_int8_quantisation_runs(tiny_model: PatchCoreModel, tmp_path: Path) -> None:
    fp32 = export_onnx(tiny_model, tmp_path / "m.onnx", 64)
    rng = np.random.default_rng(1)
    calib = [rng.random((3, 64, 64), dtype=np.float32) for _ in range(4)]
    reader = GoodImageReader(calib)
    assert reader.get_next() is not None
    reader.rewind()
    int8 = quantize_int8(fp32, tmp_path / "q.onnx", calib, ["Conv"])
    out = cpu_session(int8).run(None, {"image": calib[0][None]})
    assert out[1].shape == (1, 64, 64)


def test_ort_chunked_calibration_still_drops_data(
    tiny_model: PatchCoreModel, tmp_path: Path
) -> None:
    """FAIL-014: ORT's CalibMaxIntermediateOutputs calibrates on the last images only.

    If this test fails, ONNX Runtime has fixed the defect and the option could bound the
    calibration memory of ``quantize_int8``.
    """
    import onnx
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32 = export_onnx(tiny_model, tmp_path / "m.onnx", 64)
    pre = tmp_path / "pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    rng = np.random.default_rng(2)
    calib = [rng.random((3, 64, 64), dtype=np.float32) for _ in range(5)]

    def scales(name: str, images: list[np.ndarray], extra: dict[str, int]) -> dict[str, float]:
        quantize_static(
            str(pre),
            str(tmp_path / name),
            GoodImageReader(images),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv"],
            calibrate_method=CalibrationMethod.MinMax,
            extra_options=extra,
        )
        g = onnx.load(str(tmp_path / name)).graph
        return {
            t.name: float(onnx.numpy_helper.to_array(t))
            for t in g.initializer
            if t.name.endswith("_scale") and not t.dims
        }

    every = scales("all.onnx", calib, {})
    chunked = scales("chunked.onnx", calib, {"CalibMaxIntermediateOutputs": 2})
    last_only = scales("last.onnx", calib[4:], {})
    assert chunked == last_only
    assert chunked != every


def test_latency_ms() -> None:
    lat = latency_ms(lambda: sum(range(100)), runs=20, warmup=2)
    assert lat["runs"] == 20
    assert 0 <= lat["p50_ms"] <= lat["p95_ms"]


def test_run_edge_benchmark_end_to_end(synthetic_visa: SyntheticVisa, tmp_path: Path) -> None:
    out = tmp_path / "EXP-002.json"
    payload = run_edge_benchmark(
        categories=("candle",),
        seed=0,
        coreset_ratio=0.1,
        image_size=64,
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        work_dir=tmp_path / "onnx",
        out_json=out,
        data_fingerprint=None,
        command="pytest",
        latency_runs=5,
        tracking=False,
        n_quant_calibration=8,
        embedder=PatchEmbedder(TinyTrunk()),
    )
    rec = payload["categories"][0]
    assert rec["onnx_vs_torch_max_rel_diff"] < 1e-3
    assert set(rec["variants"]) == {"onnx_fp32", "onnx_int8_conv", "onnx_int8_all"}
    assert rec["variants"]["onnx_fp32"]["score_rank_corr_vs_fp32"] == pytest.approx(1.0)
    assert rec["variants"]["onnx_fp32"]["accuracy"]["image_auroc"] > 0.9
    assert json.loads(out.read_text())["meta"]["experiment"] == "EXP-002"
    small = run_edge_benchmark(
        categories=("candle",),
        seed=1,
        coreset_ratio=0.05,
        image_size=64,
        data_root=synthetic_visa.root,
        split_csv=synthetic_visa.csv,
        work_dir=tmp_path / "onnx2",
        out_json=tmp_path / "b.json",
        data_fingerprint=None,
        command="pytest",
        latency_runs=3,
        tracking=False,
        n_quant_calibration=4,
        int8_all=False,
        embedder=PatchEmbedder(TinyTrunk()),
    )
    assert set(small["categories"][0]["variants"]) == {"onnx_fp32", "onnx_int8_conv"}
