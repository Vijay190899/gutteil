"""The C++ runner (edge/cpp) against the Python reference, on a tiny package built here.

These tests need the compiled ``gutteil-runner``: ``$GUTTEIL_RUNNER`` or
``edge/cpp/build/gutteil-runner``. Without it they are skipped; the ``cpp-runner`` CI job
builds the runner and runs them.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import pytest
from PIL import Image

from gutteil.exp008 import run_exp008
from gutteil.package import PackageRunner, load_package, preprocess, session_for
from tests.conftest import make_synthetic_visa
from tests.pkgutil import SIZE, build_tiny_package, edit_manifest, write_images
from tests.test_exp008 import tiny_build

RUNNER = Path(
    os.environ.get(
        "GUTTEIL_RUNNER",
        str(Path(__file__).resolve().parents[1] / "edge" / "cpp" / "build" / "gutteil-runner"),
    )
)
# Skipped when the runner was never built; when $GUTTEIL_RUNNER names it (as in CI), a missing
# binary fails the tests instead of skipping them.
pytestmark = pytest.mark.skipif(
    "GUTTEIL_RUNNER" not in os.environ and not RUNNER.is_file(),
    reason=f"no C++ runner at {RUNNER}",
)

# Sizes that exercise every resize path: downscale with the horizontal pass first, a tall
# image (vertical pass first), upscaling, one axis unchanged, and no resize at all.
SIZES = [(64, 64), (200, 150), (97, 301), (31, 17), (64, 200), (640, 480), (300, 64)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pkg, _ = build_tiny_package(tmp_path_factory.mktemp("cpp"))
    return pkg


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(RUNNER), *args], capture_output=True, text=True, check=False)


def runner_error(stderr: str) -> dict[str, Any]:
    """The runner's own JSON error line, wherever it is on stderr."""
    found = [json.loads(x) for x in stderr.splitlines() if x.startswith('{"error"')]
    assert len(found) == 1, stderr
    return found[0]


def lines(out: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in out.splitlines() if x.strip()]


def test_version() -> None:
    r = run("--version")
    assert r.returncode == 0
    info = json.loads(r.stdout)
    assert info["package_format"] == 1
    assert info["onnxruntime"] == onnxruntime.__version__


def test_preprocessing_is_bit_identical(tiny: Path, tmp_path: Path) -> None:
    pkg = load_package(tiny)
    for p in write_images(tmp_path / "imgs", SIZES):
        dump = tmp_path / "x.f32"
        r = run("--package", str(tiny), "--alpha", "0.05", "--dump-input", str(dump), str(p))
        assert r.returncode == 0, r.stderr
        got = np.fromfile(dump, dtype=np.float32).reshape(1, 3, SIZE, SIZE)
        want = preprocess(p, pkg.preprocessing)
        assert np.array_equal(got, want), f"{p.name}: max diff {np.abs(got - want).max()}"


@pytest.mark.parametrize("precision", ["fp32", "int8"])
@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_scores_and_verdicts_match_python(
    tiny: Path, tmp_path: Path, precision: str, alpha: float
) -> None:
    folder = tmp_path / "imgs"
    write_images(folder, SIZES, seed=1)
    r = run(
        "--package",
        str(tiny),
        "--alpha",
        str(alpha),
        "--precision",
        precision,
        "--dir",
        str(folder),
    )
    assert r.returncode == 0, r.stderr
    cpp = lines(r.stdout)
    runner = PackageRunner(load_package(tiny), precision)
    py = [runner.verdict(p.name, runner.judge(p), alpha) for p in sorted(folder.iterdir())]
    assert [c["id"] for c in cpp] == [p["id"] for p in py]
    for c, p in zip(cpp, py, strict=True):
        assert abs(c["score"] - p["score"]) <= 1e-5
        assert (c["verdict"], c["tau"], c["alpha"], c["model"], c["calibration_n"]) == (
            p["verdict"],
            p["tau"],
            p["alpha"],
            p["model"],
            p["calibration_n"],
        )
        assert c["latency_ms"]["total"] >= c["latency_ms"]["inference"] > 0


def test_jpeg_scores_match_the_model_on_the_decoded_tensor(tiny: Path, tmp_path: Path) -> None:
    """stb_image and Pillow may decode JPEG differently; the model itself must still agree."""
    src = write_images(tmp_path / "src", [(120, 90)])[0]
    jpg = tmp_path / "part.jpg"
    with Image.open(src) as img:
        img.save(jpg, quality=85)
    dump = tmp_path / "x.f32"
    r = run("--package", str(tiny), "--alpha", "0.05", "--dump-input", str(dump), str(jpg))
    assert r.returncode == 0, r.stderr
    score = lines(r.stdout)[0]["score"]
    tensor = np.fromfile(dump, dtype=np.float32).reshape(1, 3, SIZE, SIZE)
    sess = session_for(tiny / "model.onnx")
    assert score == float(sess.run(["score"], {"image": tensor})[0][0])


def test_bench_mode(tiny: Path, tmp_path: Path) -> None:
    p = write_images(tmp_path, [(90, 70)])[0]
    r = run("--package", str(tiny), "--alpha", "0.01", "--bench", "5", str(p))
    assert r.returncode == 0, r.stderr
    b = json.loads(r.stdout)
    assert (b["mode"], b["runs"], b["warmup"], b["id"]) == ("bench", 5, 10, p.name)
    for key in ("model_ms", "end_to_end_ms"):
        assert 0 < b[key]["p50"] <= b[key]["p95"]
    assert b["startup_ms"] > 0
    assert b["peak_rss_mb"] > 0


def test_bad_inputs_are_reported_per_part(tiny: Path, tmp_path: Path) -> None:
    folder = tmp_path / "imgs"
    good = write_images(folder, [(64, 64)])[0]
    (folder / "broken.png").write_bytes(b"\x89PNG not really")
    (folder / "notes.txt").write_text("ignored")
    r = run("--package", str(tiny), "--alpha", "0.05", "--dir", str(folder))
    assert r.returncode == 3
    out = lines(r.stdout)
    assert [o["id"] for o in out] == ["broken.png", good.name]
    assert out[0]["error"] == "bad_input"
    assert "verdict" in out[1]
    r = run("--package", str(tiny), "--alpha", "0.05", str(tmp_path / "missing.png"))
    assert r.returncode == 3
    assert lines(r.stdout)[0]["error"] == "bad_input"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"preprocessing.roi_mask": "roi.png"}, "roi_mask"),
        ({"format_version": 2}, "format_version"),
        ({"input.name": "pixels"}, "model input"),
        ({"outputs.score": "nope"}, "no output"),
        (
            {
                "input.shape": [1, 3, 32, 32],
                "preprocessing.resize.width": 32,
                "preprocessing.resize.height": 32,
            },
            "shape or type",
        ),
    ],
)
def test_bad_packages_stop_with_exit_2(
    tiny: Path, tmp_path: Path, change: dict[str, object], message: str
) -> None:
    bad = edit_manifest(tiny, tmp_path / "bad", change)
    img = write_images(tmp_path, [(64, 64)])[0]
    r = run("--package", str(bad), "--alpha", "0.05", str(img))
    assert r.returncode == 2
    err = runner_error(r.stderr)
    assert err["error"] == "bad_package"
    assert message in err["message"]
    assert r.stdout == ""


def test_tampered_model_is_refused(tiny: Path, tmp_path: Path) -> None:
    copy = edit_manifest(tiny, tmp_path / "copy", {})
    with (copy / "model.onnx").open("ab") as f:
        f.write(b"\0")
    img = write_images(tmp_path, [(64, 64)])[0]
    r = run("--package", str(copy), "--alpha", "0.05", str(img))
    assert r.returncode == 2
    assert "checksum mismatch for model.onnx" in runner_error(r.stderr)["message"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--alpha", "0.05"], "--package is required"),
        (["--package", "P"], "--alpha"),
        (["--package", "P", "--alpha", "x"], "needs a number"),
        (["--package", "P", "--alpha", "0.05"], "no image"),
        (["--package", "P", "--alpha", "0.05", "--bench", "0", "a.png"], "at least 1"),
        (["--package", "P", "--alpha", "0.05", "--bench", "2", "a.png", "b.png"], "exactly one"),
        (["--package", "P", "--alpha", "0.05", "--dir", "d", "a.png"], "not both"),
        (["--package", "P", "--alpha", "0.05", "--wat"], "unknown option"),
        (["--package", "P", "--alpha", "0.05", "--threads", "1.5", "a.png"], "integer"),
    ],
)
def test_usage_errors(args: list[str], message: str) -> None:
    r = run(*args)
    assert r.returncode == 64
    assert message in r.stderr


def test_exp008_harness_with_the_real_runner(tmp_path: Path) -> None:
    visa = make_synthetic_visa(tmp_path / "visa", n_train=130)
    payload = run_exp008(
        runner=RUNNER,
        categories=("candle",),
        seed=0,
        coreset_ratio=0.1,
        image_size=SIZE,
        data_root=visa.root,
        split_csv=visa.csv,
        packages_dir=tmp_path / "packages",
        work_dir=tmp_path / "work",
        out_json=tmp_path / "EXP-008.json",
        data_fingerprint=None,
        command="pytest",
        bench_runs=3,
        rounds=1,
        n_tensor_checks=2,
        build=tiny_build,
        tracking=False,
    )
    rec = payload["categories"][0]
    for precision in ("fp32", "int8"):
        assert rec["parity"][precision]["png"]["n_above_tol"] == 0
        assert rec["parity"][precision]["png"]["by_alpha"]["0.05"]["verdict_mismatches"] == 0
    assert rec["preprocessing"]["png"]["n_bit_identical"] == 2
    assert payload["meta"]["runner"]["onnxruntime"] == onnxruntime.__version__


def test_unknown_alpha_and_precision(tiny: Path, tmp_path: Path) -> None:
    img = write_images(tmp_path, [(64, 64)])[0]
    r = run("--package", str(tiny), "--alpha", "0.1", str(img))
    assert r.returncode == 64
    assert "0.01, 0.05" in r.stderr
    r = run("--package", str(tiny), "--alpha", "0.05", "--precision", "fp16", str(img))
    assert r.returncode == 64
    assert "no precision" in r.stderr
