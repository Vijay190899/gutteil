from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from gutteil.calibration import split_conformal_threshold
from gutteil.decision import Outcome, decide
from gutteil.device import select_device
from gutteil.figures import save_case_png
from gutteil.logs import JsonFormatter, bind_run_id, configure_logging, current_run_id, get_logger
from gutteil.tracking import Tracker, git_sha, hardware_info, peak_rss_mb, run_metadata, write_json


def test_decide_is_traceable() -> None:
    th = split_conformal_threshold(np.arange(100.0), 0.05)
    ok = decide("part-1", 10.0, th, "patchcore-v1")
    nok = decide("part-2", 99.0, th, "patchcore-v1")
    assert ok.outcome is Outcome.GUTTEIL
    assert nok.outcome is Outcome.AUSSCHUSS
    payload = nok.to_dict()
    assert payload["model_version"] == "patchcore-v1"
    assert payload["outcome"] == "ausschuss"
    assert payload["calibration_n"] == 100
    with pytest.raises(ValueError, match="NaN"):
        decide("part-3", float("nan"), th, "v1")


def test_json_logs_carry_run_id() -> None:
    import io

    configure_logging()
    configure_logging()  # idempotent: one handler
    root = logging.getLogger("gutteil")
    assert sum(getattr(h, "_gutteil", False) for h in root.handlers) == 1
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    try:
        log = get_logger("test")
        assert get_logger("gutteil.x").name == "gutteil.x"
        with bind_run_id("abc123"):
            assert current_run_id() == "abc123"
            log.info("hello", extra={"category": "pcb1"})
        assert current_run_id() is None
    finally:
        root.removeHandler(handler)
    record = json.loads(buffer.getvalue().strip().splitlines()[-1])
    assert record["event"] == "hello"
    assert record["run_id"] == "abc123"
    assert record["category"] == "pcb1"


def test_json_formatter_includes_exceptions() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        rec = logging.LogRecord(
            "gutteil", logging.ERROR, __file__, 1, "failed", None, sys.exc_info()
        )
    out = json.loads(JsonFormatter().format(rec))
    assert out["exc_type"] == "RuntimeError"


def test_metadata_and_json(tmp_path: Path) -> None:
    assert git_sha(tmp_path) == "unknown"  # not a repository
    info = hardware_info()
    assert info["python"].startswith("3.12")
    assert peak_rss_mb() > 0
    meta = run_metadata(
        experiment="X",
        command="c",
        seeds=[0],
        data_fingerprint={"combined": "f"},
        wall_time_s=1.23,
        extra={"device": "cpu"},
    )
    assert meta["wall_time_s"] == 1.2
    assert meta["device"] == "cpu"
    write_json(tmp_path / "a" / "b.json", {"b": 1, "a": 2})
    assert (tmp_path / "a" / "b.json").read_text().startswith('{\n  "a": 2')


def test_tracker_disabled_is_a_no_op(tmp_path: Path) -> None:
    tracker = Tracker("x", enabled=False)
    with tracker.run("r", {"p": 1}, {}) as run:
        run.log_metrics({"m": 1.0})
        run.log_artifact(tmp_path / "missing")
        assert run.run_id is None


def test_tracker_logs_to_sqlite(tmp_path: Path) -> None:
    import mlflow

    uri = f"sqlite:///{tmp_path / 'm.db'}"
    tracker = Tracker("unit", uri=uri)
    art = tmp_path / "note.txt"
    art.write_text("x")
    with tracker.run("r1", {"p": 1}, {"git_sha": "abc"}) as run:
        run.log_metrics({"m": 0.5, "skip": float("nan")})
        run.log_artifact(art)
    got = mlflow.get_run(run.run_id)
    assert got.data.metrics == {"m": 0.5}
    assert got.data.tags["git_sha"] == "abc"


def test_select_device() -> None:
    assert select_device("cpu").type == "cpu"
    assert select_device("auto").type in ("cpu", "mps")


def test_case_png(tmp_path: Path) -> None:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:10, 5:10] = True
    amap = np.random.default_rng(0).random((32, 32))
    save_case_png(
        tmp_path / "c.png", image=img, mask=mask, anomaly_map=amap, threshold=0.5, title="t"
    )
    assert (tmp_path / "c.png").stat().st_size > 1000
    from PIL import Image

    with Image.open(tmp_path / "c.png") as img:
        assert img.mode == "P"  # palette-compressed
