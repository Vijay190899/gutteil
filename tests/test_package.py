"""Model package format, the streaming coreset and the Python reference runner."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from gutteil import cli
from gutteil.data.visa import read_split_csv, select
from gutteil.evaluate import embed_samples
from gutteil.features import PatchEmbedder
from gutteil.package import (
    PackageError,
    PackageRunner,
    Preprocessing,
    load_package,
    percentile_stats,
    preprocess,
    to_tensor,
)
from gutteil.package_build import streaming_memory_bank
from gutteil.patchcore import build_memory_bank
from tests.conftest import TinyTrunk, make_synthetic_visa
from tests.pkgutil import DELETE, SIZE, build_tiny_package, edit_manifest, write_images


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pkg, _ = build_tiny_package(tmp_path_factory.mktemp("pkg"))
    return pkg


def test_manifest_contents(tiny: Path) -> None:
    m = json.loads((tiny / "manifest.json").read_text())
    assert (m["format"], m["format_version"]) == ("gutteil.package", 1)
    assert sorted(p.name for p in tiny.iterdir()) == [
        "manifest.json",
        "model-int8.onnx",
        "model.onnx",
    ]
    assert not tiny.with_name("pkg.staging").exists()
    assert m["input"]["shape"] == [1, 3, SIZE, SIZE]
    assert m["preprocessing"]["roi_mask"] is None
    assert m["preprocessing"]["resize"]["method"] == "pillow_bilinear_antialias"
    for precision in ("fp32", "int8"):
        ts = m["precisions"][precision]["thresholds"]
        assert [t["alpha"] for t in ts] == [0.01, 0.05]
        assert all(t["n_calibration"] == 100 for t in ts)
        assert [t["rank"] for t in ts] == [100, 96]
    prov = m["provenance"]
    assert prov["split"]["n_calibration"] == 100
    assert prov["export_check_max_rel_diff_vs_torch"] < 1e-3
    assert prov["code_sha"]
    assert prov["build_peak_rss_mb"] > 0
    assert m["model"]["bank_size"] > 0
    pipe = m["pipeline"]
    assert pipe["roi"] == "in-graph"
    assert pipe["roi_grid"] == [SIZE // 8, SIZE // 8]
    assert 0.0 < pipe["roi_share_of_patches"] <= 1.0
    pkg = load_package(tiny)
    assert pkg.name == "candle-s0"
    assert pkg.threshold("int8", 0.05).rank == 96
    assert pkg.model_id("fp32").startswith("candle-s0@")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "other"}, "format is not"),
        ({"format_version": 2}, "not supported"),
        ({"preprocessing.roi_mask": "roi.png"}, "roi_mask"),
        ({"preprocessing.resize.method": "nearest"}, "resize method"),
        ({"preprocessing.layout": "NHWC"}, "layout"),
        ({"preprocessing.std": [1, 0, 1]}, "std"),
        ({"input.shape": [1, 3, 32, 32]}, "input shape"),
        ({"files": {"../x.onnx": {"sha256": "0" * 64}}}, "unsafe"),
        ({"precisions.fp32.file": "other.onnx"}, "no checksum"),
        ({"precisions.fp32.thresholds": []}, "invalid thresholds"),
        ({"precisions.int8.thresholds.0.alpha": 1.5}, "invalid thresholds"),
        ({"precisions": {}}, "no precisions"),
        ({"outputs": DELETE}, "malformed"),
        ({"outputs.score": 3}, "must be names"),
        ({"input": DELETE}, "malformed"),
    ],
)
def test_manifest_validation(
    tiny: Path, tmp_path: Path, change: dict[str, object], message: str
) -> None:
    bad = edit_manifest(tiny, tmp_path / "bad", change)
    with pytest.raises(PackageError, match=message):
        load_package(bad)


def test_checksums_and_missing_files(tiny: Path, tmp_path: Path) -> None:
    copy = edit_manifest(tiny, tmp_path / "copy", {})
    (copy / "model-int8.onnx").write_bytes(b"tampered")
    with pytest.raises(PackageError, match="checksum mismatch"):
        load_package(copy)
    load_package(copy, verify=False)
    (copy / "model-int8.onnx").unlink()
    with pytest.raises(PackageError, match="missing"):
        load_package(copy)
    with pytest.raises(PackageError, match="no manifest"):
        load_package(tmp_path)
    (tmp_path / "manifest.json").write_text("{not json")
    with pytest.raises(PackageError, match="invalid JSON"):
        load_package(tmp_path)


def test_threshold_and_precision_lookup(tiny: Path) -> None:
    pkg = load_package(tiny)
    with pytest.raises(PackageError, match=r"no threshold for alpha 0\.1"):
        pkg.threshold("fp32", 0.1)
    with pytest.raises(PackageError, match="no precision"):
        pkg.model_path("fp16")


def test_preprocessing_arithmetic(tmp_path: Path) -> None:
    pre = Preprocessing(4, 2, divide_by=255.0, mean=(0.5, 0.5, 0.5), std=(0.25, 0.5, 1.0))
    rgb = np.zeros((2, 4, 3), np.uint8)
    rgb[..., 0] = 255
    x = to_tensor(rgb, pre)
    assert x.shape == (1, 3, 2, 4)
    assert x.dtype == np.float32
    assert np.all(x[0, 0] == 2.0)
    assert np.all(x[0, 1] == -1.0)
    assert np.all(x[0, 2] == -0.5)
    p = write_images(tmp_path, [(40, 30)])[0]
    y = preprocess(p, Preprocessing(16, 16))
    assert y.shape == (1, 3, 16, 16)
    assert 0.0 <= float(y.min()) <= float(y.max()) <= 1.0
    assert Preprocessing.from_dict(Preprocessing(16, 8).to_dict()) == Preprocessing(16, 8)


def test_streaming_bank_equals_in_memory_bank(tmp_path: Path) -> None:
    visa = make_synthetic_visa(tmp_path / "visa", n_train=150)
    fit = select(read_split_csv(visa.csv), "candle", split="train")
    assert len(fit) == 150  # three groups of 64, 64 and 22 images
    emb = PatchEmbedder(TinyTrunk()).eval()
    cpu = torch.device("cpu")
    with ThreadPoolExecutor(2) as pool:
        store, _ = embed_samples(emb, visa.root, fit, SIZE, 16, cpu, pool)
    ref = build_memory_bank(
        store, range(len(fit)), coreset_ratio=0.05, projection_dim=4, seed=3, device=cpu
    )
    got, grid = streaming_memory_bank(
        emb, visa.root, fit, SIZE, coreset_ratio=0.05, seed=3, device=cpu, projection_dim=4
    )
    assert grid == (SIZE // 8, SIZE // 8)
    assert got.shape == ref.shape
    assert torch.equal(got, ref)
    with pytest.raises(ValueError, match="no fit images"):
        streaming_memory_bank(emb, visa.root, [], SIZE, coreset_ratio=0.1, seed=0, device=cpu)


def test_judge_cli(tiny: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    imgs = write_images(tmp_path / "imgs", [(64, 64), (80, 50), (30, 90)])
    (tmp_path / "imgs" / "notes.txt").write_text("not an image")
    base = ["judge", "--package", str(tiny), "--alpha", "0.05"]
    assert cli.main([*base, "--dir", str(tmp_path / "imgs")]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [x["id"] for x in lines] == [p.name for p in imgs]
    pkg = load_package(tiny)
    tau = pkg.threshold("fp32", 0.05).tau
    for line in lines:
        assert line["tau"] == tau
        assert line["verdict"] == ("ausschuss" if line["score"] > tau else "gutteil")
        assert line["calibration_n"] == 100
        assert set(line["latency_ms"]) == {"decode", "preprocess", "inference", "total"}
    assert cli.main([*base, "--precision", "int8", str(imgs[0])]) == 0
    one = json.loads(capsys.readouterr().out)
    assert one["precision"] == "int8"
    assert one["model"] == pkg.model_id("int8")

    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    assert cli.main([*base, str(imgs[0]), str(broken)]) == 3
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[1] == {"id": "broken.png", "error": "bad_input", "message": out[1]["message"]}

    assert cli.main([*base, "--bench", "3", str(imgs[1])]) == 0
    b = json.loads(capsys.readouterr().out)
    assert (b["mode"], b["runs"], b["runner"]) == ("bench", 3, "python")
    assert b["model_ms"]["p50"] <= b["model_ms"]["p95"]
    assert b["peak_rss_mb"] > 0
    assert cli.main([*base, "--bench", "3", str(imgs[0]), str(imgs[1])]) == 64
    assert cli.main(base) == 64
    assert cli.main(["judge", "--package", str(tmp_path), "--alpha", "0.05", str(imgs[0])]) == 2
    assert cli.main([*base[:3], "--alpha", "0.2", str(imgs[0])]) == 2
    capsys.readouterr()


def test_runner_matches_onnx_session(tiny: Path, tmp_path: Path) -> None:
    pkg = load_package(tiny)
    runner = PackageRunner(pkg, "fp32")
    p = write_images(tmp_path, [(100, 60)])[0]
    j = runner.judge(p)
    assert j.score == runner.run(preprocess(p, pkg.preprocessing))
    with Image.open(p) as img:
        assert img.size == (100, 60)


def test_percentile_stats_match_numpy() -> None:
    v = [5.0, 1.0, 3.0, 2.0, 4.0]
    s = percentile_stats(v)
    assert s == {"p50": 3.0, "p95": pytest.approx(4.8), "mean": 3.0}


def test_package_cli_plumbing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake_build(**kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {}

    monkeypatch.setattr("gutteil.package_build.build_package", fake_build)
    out = tmp_path / "p"
    code = cli.main(["package", "--category", "pcb1", "--alphas", "0.05", "--out", str(out)])
    assert code == 0
    assert seen["category"] == "pcb1"
    assert seen["int8"] is False
    assert seen["alphas"] == (0.05,)
    assert seen["out_dir"] == out
    assert seen["coreset_ratio"] == 0.01
    assert seen["roi"] is True
    assert cli.main(["package", "--category", "pcb1", "--int8", "--no-roi", "--out", str(out)]) == 0
    assert seen["int8"] is True
    assert seen["roi"] is False


def test_baseline_package_without_roi(tmp_path: Path) -> None:
    pkg, _ = build_tiny_package(tmp_path, int8=False, roi=False)
    m = json.loads((pkg / "manifest.json").read_text())
    assert m["pipeline"] == {"roi": "none"}
    assert sorted(m["precisions"]) == ["fp32"]
