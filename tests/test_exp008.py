"""EXP-008 harness plumbing on synthetic data, with a stand-in runner.

The stand-in is a script that answers like ``gutteil-runner`` by calling the Python
reference (``gutteil judge``), so the harness logic runs in CI without the C++ build; the
real binary is exercised in tests/test_cpp_runner.py.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from gutteil import cli
from gutteil.data.visa import read_split_csv
from gutteil.exp008 import compare, part_name, run_exp008
from gutteil.features import PatchEmbedder
from gutteil.package_build import build_package
from tests.conftest import TinyTrunk, make_synthetic_visa

FAKE_RUNNER = """import json, sys
from pathlib import Path
import onnxruntime
from gutteil.cli import main
from gutteil.package import load_package, preprocess

args = sys.argv[1:]
if args == ["--version"]:
    print(json.dumps({"runner": "stand-in", "onnxruntime": onnxruntime.__version__,
                      "package_format": 1}))
    sys.exit(0)
if "--dump-input" in args:
    i = args.index("--dump-input")
    dump = args[i + 1]
    del args[i : i + 2]
    pkg = load_package(Path(args[args.index("--package") + 1]))
    preprocess(Path(args[-1]), pkg.preprocessing).tofile(dump)
sys.exit(main(["judge", *args]))
"""


def tiny_build(**kwargs: Any) -> dict[str, Any]:
    kwargs.update(embedder=PatchEmbedder(TinyTrunk()), device_name="cpu", n_quant_calibration=8)
    kwargs["image_size"] = 64
    kwargs["coreset_ratio"] = 0.1
    return build_package(**kwargs)


def fake_runner(tmp: Path) -> Path:
    """A /bin/sh wrapper (interpreter paths may contain spaces, which a shebang cannot)."""
    script = tmp / "fake_runner.py"
    script.write_text(FAKE_RUNNER)
    path = tmp / "fake-runner"
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    path.chmod(0o755)
    return path


def test_run_exp008_with_a_stand_in_runner(tmp_path: Path) -> None:
    visa = make_synthetic_visa(tmp_path / "visa", n_train=130)
    out = tmp_path / "EXP-008.json"
    kwargs: dict[str, Any] = {
        "runner": fake_runner(tmp_path),
        "categories": ("candle",),
        "seed": 0,
        "coreset_ratio": 0.1,
        "image_size": 64,
        "data_root": visa.root,
        "split_csv": visa.csv,
        "packages_dir": tmp_path / "packages",
        "work_dir": tmp_path / "work",
        "out_json": out,
        "data_fingerprint": None,
        "command": "pytest",
        "bench_runs": 3,
        "rounds": 1,
        "n_tensor_checks": 2,
        "build": tiny_build,
        "tracking": False,
    }
    payload = run_exp008(**kwargs, exp002_onnx_dir=tmp_path / "no-exp002")
    rec = payload["categories"][0]
    assert rec["package"]["built_in_this_run"]
    assert rec["n_test"] == 20
    assert rec["n_test_defective"] == 10
    for precision in ("fp32", "int8"):
        for form in ("png", "jpeg"):
            block = rec["parity"][precision][form]
            assert block["n"] == 20
            assert block["max_abs_diff"] == 0.0
            assert block["n_identical"] == 20
            assert block["by_alpha"]["0.01"]["verdict_mismatches"] == 0
        lat = rec["latency"][precision]
        for who in ("cpp", "python"):
            assert len(lat[who]["rounds"]) == 1
            assert lat[who]["summary"]["model_p50_ms"] > 0
            assert lat[who]["summary"]["cold_start_s"] > 0
    assert rec["preprocessing"]["png"] == {
        "n": 2,
        "n_bit_identical": 2,
        "max_diff_grey_levels": 0.0,
        "mean_share_of_values_differing": 0.0,
    }
    assert rec["exp002_reference"] is None
    stored = json.loads(out.read_text())
    assert stored["meta"]["experiment"] == "EXP-008"
    assert stored["meta"]["runner"]["runner"] == "stand-in"
    assert stored["config"]["parity_tolerance"] == 1e-5
    tables = subprocess.run(
        [sys.executable, "scripts/exp008_tables.py", str(out)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "| candle | fp32 | 20 | 0 | 20 of 20 | 0 / 0 | 2 of 2 |" in tables
    assert "| candle | int8 | C++ |" in tables
    assert "Load average" in tables

    # A second run reuses the package and the staged images; an EXP-002 export of the same
    # graph is recognised as identical.
    ref_dir = tmp_path / "exp002"
    ref_dir.mkdir()
    shutil.copy(tmp_path / "packages" / "candle-s0" / "model.onnx", ref_dir / "candle-fp32.onnx")
    again = run_exp008(**{**kwargs, "rounds": 1, "bench_runs": 2}, exp002_onnx_dir=ref_dir)
    rec2 = again["categories"][0]
    assert not rec2["package"]["built_in_this_run"]
    bank = rec2["package"]["bank_size"]
    ref = rec2["exp002_reference"]
    shape = ref["bank_shape"]  # constant folding may store the bank transposed
    assert sorted(shape) == sorted([bank, 16])
    assert ref == {
        "reference": "candle-fp32.onnx",
        "bank_shape": shape,
        "reference_bank_shape": shape,
        "bank_identical": True,
        "max_abs_diff": 0.0,
    }
    assert rec2["package"]["pipeline"]["roi"] == "in-graph"
    (tmp_path / "again.json").write_text(json.dumps(again))
    tables = subprocess.run(
        [sys.executable, "scripts/exp008_tables.py", str(tmp_path / "again.json")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "against EXP-002" in tables
    dims = " × ".join(map(str, shape))
    assert f"| candle | {dims} | {dims} | yes | 0 |" in tables


def test_compare_counts_differences() -> None:
    a = [
        {"id": "x", "score": 1.0, "verdict": "gutteil"},
        {"id": "y", "score": 2.0, "verdict": "ausschuss"},
    ]
    b = [
        {"id": "x", "score": 1.0, "verdict": "gutteil"},
        {"id": "y", "score": 2.5, "verdict": "gutteil"},
    ]
    c = compare(a, b)
    assert (c["n_identical"], c["n_above_tol"], c["verdict_mismatches"]) == (1, 1, 1)
    assert c["max_abs_diff"] == 0.5
    assert c["max_rel_diff"] == pytest.approx(0.2)
    assert c["mismatched_ids"] == ["y"]
    with pytest.raises(RuntimeError, match="different files"):
        compare(a, b[:1])


def test_part_names_are_unique(tmp_path: Path) -> None:
    visa = make_synthetic_visa(tmp_path / "v")
    test = [s for s in read_split_csv(visa.csv) if s.split == "test"]
    names = {part_name(s, ".png") for s in test}
    assert len(names) == len(test)
    assert any(n.startswith("bad_") for n in names)


def test_cli_exp008(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(["exp008", "--runner", str(tmp_path / "none")]) == 1
    seen: dict[str, Any] = {}
    monkeypatch.setattr("gutteil.exp008.run_exp008", lambda **kw: seen.update(kw))
    runner = tmp_path / "runner"
    runner.write_text("")
    assert cli.main(["exp008", "--runner", str(runner), "--categories", "pcb1", "--runs", "7"]) == 0
    assert seen["categories"] == ("pcb1",)
    assert seen["bench_runs"] == 7
    assert seen["rounds"] == 3
