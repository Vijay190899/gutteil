"""Capture station tests with fake camera sources (image folder, video file, fake device).

No test opens a real camera or a window: the live webcam path is only exercised through a
fake ``VideoCapture``-like device.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from gutteil import cli
from gutteil.capture import (
    SETTINGS_PROPS,
    Action,
    CameraUnavailableError,
    CaptureConfig,
    CaptureError,
    CaptureStore,
    Controller,
    ControlResult,
    FileSource,
    FrameStats,
    Mode,
    OpenCVCamera,
    PlacementTracker,
    QualityBand,
    Rect,
    Targets,
    _default_backend,
    controls_table,
    frame_stats,
    parse_size,
    placement_rect,
    render_overlay,
    run_capture,
)

W, H = 160, 120


def textured(seed: int, brightness: int = 120, w: int = W, h: int = H) -> np.ndarray:
    """A BGR frame with random blocks (sharp edges) around a given brightness."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(-40, 40, size=(h // 8 + 1, w // 8 + 1, 3))
    img = np.kron(blocks, np.ones((8, 8, 1)))[:h, :w] + brightness
    return np.clip(img, 0, 255).astype(np.uint8)


def write_frames(folder: Path, frames: Iterable[np.ndarray]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(folder / f"{i:04d}.png"), f)
    return folder


class ScriptedDisplay:
    """Feeds a fixed key sequence, then 'q'; remembers what was shown."""

    def __init__(self, keys: Iterable[int | str]) -> None:
        self.keys = [ord(k) if isinstance(k, str) else k for k in keys]
        self.shown = 0
        self.last: np.ndarray | None = None
        self.closed = False

    def show(self, image: np.ndarray) -> None:
        self.shown += 1
        self.last = image

    def poll_key(self, wait_ms: int) -> int:
        return self.keys.pop(0) if self.keys else ord("q")

    def close(self) -> None:
        self.closed = True


def wait(n: int) -> list[int]:
    return [-1] * n


def fast_config(**kw: Any) -> CaptureConfig:
    base: dict[str, Any] = {"warmup_frames": 2, "baseline_frames": 3, "max_fps": 0}
    base.update(kw)
    return CaptureConfig(**base)


def read_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- geometry, statistics, band ---------------------------------------------------------------


def test_placement_rect_is_centred_square() -> None:
    r = placement_rect(1280, 720, 0.8)
    assert (r.w, r.h) == (576, 576)
    assert (r.x, r.y) == (352, 72)
    with pytest.raises(CaptureError):
        placement_rect(640, 480, 0.05)


def test_frame_stats() -> None:
    rect = Rect(0, 0, W, H)
    flat = np.full((H, W, 3), 100, np.uint8)
    s = frame_stats(flat, rect)
    assert s.brightness == pytest.approx(100.0)
    assert s.sharpness == 0.0
    assert s.clipped_pct == 0.0
    assert frame_stats(textured(0), rect).sharpness > 100
    white = np.full((H, W, 3), 255, np.uint8)
    assert frame_stats(white, rect).clipped_pct == 100.0


def test_quality_band_warnings() -> None:
    base = [FrameStats(100, 10, 400, 0), FrameStats(104, 10, 500, 0), FrameStats(96, 10, 450, 0)]
    band = QualityBand.from_baseline(base, brightness_tol=10, sharpness_factor=2)
    assert (band.brightness_low, band.brightness_high) == (90, 110)
    assert (band.sharpness_low, band.sharpness_high) == (225, 900)
    assert band.warnings(FrameStats(100, 10, 450, 0)) == []
    assert band.warnings(FrameStats(80, 10, 450, 0)) == ["too dark"]
    assert band.warnings(FrameStats(120, 10, 100, 0)) == ["too bright", "blurred"]
    assert band.warnings(FrameStats(100, 10, 1000, 0)) == ["sharpness jump"]
    with pytest.raises(CaptureError):
        QualityBand.from_baseline([], 10, 2)
    with pytest.raises(CaptureError):
        QualityBand.from_baseline(base, 10, 1.0)


def test_placement_tracker() -> None:
    rect = Rect(0, 0, W, H)
    tr = PlacementTracker(threshold=2.0)
    a = PlacementTracker.thumbnail(textured(1), rect)
    b = PlacementTracker.thumbnail(textured(2), rect)
    assert tr.assign(a)[:2] == (0, False)
    pid, same, diff = tr.assign(a.copy())
    assert (pid, same, diff) == (0, True, 0.0)
    assert tr.assign(b)[:2] == (1, False)
    tr.forget_last()
    assert tr.assign(a)[:2] == (0, True)
    tr.forget_last()
    tr.forget_last()
    tr.forget_last()
    tr.forget_last()  # empty history: no error
    assert tr.assign(b)[:2] == (2, False)  # ids are never reused


# --- keys -------------------------------------------------------------------------------------


def press(c: Controller, keys: Iterable[int | str]) -> list[Action]:
    return [c.handle(ord(k) if isinstance(k, str) else k) for k in keys]


def test_controller_classes_and_actions() -> None:
    c = Controller()
    assert press(c, [-1, " "]) == [Action.NONE, Action.NONE]
    assert "press g or d first" in c.message
    assert press(c, ["g", " "]) == [Action.NONE, Action.SAVE]
    assert c.class_label == "good"
    assert press(c, ["u", "b", "x", "q"]) == [
        Action.UNDO,
        Action.REBASELINE,
        Action.NONE,
        Action.QUIT,
    ]


def test_controller_defect_type_prompt() -> None:
    c = Controller()
    press(c, ["d"])
    assert c.mode is Mode.TYPING
    # typed keys are text, not commands; space becomes '_', upper case is lowered
    acts = press(c, ["S", "c", "r", "a", "t", "c", "h", "x", 8, " ", "1", "!", "q"])
    assert set(acts) == {Action.NONE}
    assert c.typed == "scratch_1q"
    press(c, [127])
    assert c.typed == "scratch_1"
    press(c, [13])
    assert (c.label, c.defect_type, c.mode) == ("defect", "scratch_1", Mode.NORMAL)
    assert c.class_label == "defect/scratch_1"
    # Enter alone reuses the last type; Esc cancels and keeps the class
    press(c, ["g", "d"])
    assert "scratch_1" in c.message
    press(c, [10])
    assert c.defect_type == "scratch_1"
    press(c, ["g", "d", "z", 27])
    assert (c.mode, c.label) == (Mode.NORMAL, "good")
    # an invalid name stays in the prompt
    c2 = Controller()
    press(c2, ["d", "_", 13])
    assert c2.mode is Mode.TYPING
    assert c2.label is None
    press(c2, ["d"] * 40)
    assert len(c2.typed) == 32


# --- sources ----------------------------------------------------------------------------------


def test_file_source_folder_loops(tmp_path: Path) -> None:
    folder = write_frames(tmp_path / "f", [textured(i) for i in range(3)])
    (folder / "notes.txt").write_text("ignored")
    src = FileSource(folder)
    frames = [src.read() for _ in range(4)]
    assert all(f is not None and f.shape == (H, W, 3) for f in frames)
    assert np.array_equal(frames[0], frames[3])
    assert src.describe()["kind"] == "image_folder"
    assert src.lock_controls() == []
    assert src.settings() == {}
    once = FileSource(folder, loop=False)
    assert [once.read() is None for _ in range(4)] == [False, False, False, True]
    src.close()


def test_file_source_video(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (W, H))
    for i in range(4):
        writer.write(textured(i))
    writer.release()
    src = FileSource(path)
    got = [src.read() for _ in range(6)]  # loops after the 4th frame
    assert all(f is not None and f.shape == (H, W, 3) for f in got)
    assert src.describe() == {"kind": "video_file", "path": str(path)}
    src.close()
    once = FileSource(path, loop=False)
    assert [once.read() is None for _ in range(5)][-1]
    once.close()


def test_file_source_errors(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(CaptureError, match="no images"):
        FileSource(tmp_path / "empty")
    with pytest.raises(CaptureError, match="not an image folder"):
        FileSource(tmp_path / "missing")
    bad_video = tmp_path / "bad.mp4"
    bad_video.write_bytes(b"not a video")
    with pytest.raises(CaptureError, match="could not be opened"):
        FileSource(bad_video)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "a.png").write_bytes(b"not a png")
    with pytest.raises(CaptureError, match="not a readable image"):
        FileSource(broken).read()


class FakeDevice:
    """Stands in for cv2.VideoCapture: settable properties per backend, scripted reads."""

    def __init__(
        self,
        backend: str = "V4L2",
        supported: Iterable[int] = (),
        opened: bool = True,
        frames: int = 1000,
        initial: dict[int, float] | None = None,
    ) -> None:
        self.backend = backend
        self.supported = set(supported)
        self.opened = opened
        self.values: dict[int, float] = dict(initial or {})
        self.frames = frames
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self.opened

    def read(self) -> tuple[bool, Any]:
        if self.frames <= 0:
            return False, None
        self.frames -= 1
        return True, textured(self.frames)

    def set(self, prop: int, value: float) -> bool:
        if prop in self.supported:
            self.values[prop] = value
            return True
        return False

    def get(self, prop: int) -> float:
        return self.values.get(prop, 0.0)

    def getBackendName(self) -> str:  # noqa: N802
        return self.backend

    def release(self) -> None:
        self.released = True


def test_camera_lock_reports_accepted_controls() -> None:
    p = SETTINGS_PROPS
    dev = FakeDevice(
        "V4L2",
        supported=p.values(),
        initial={p["exposure"]: 156.0, p["white_balance_temperature"]: 4600.0, p["focus"]: 30.0},
    )
    cam = OpenCVCamera(0, (1280, 720), open_device=lambda _i: dev)
    assert all(r.accepted for r in cam.size_results)
    results = {r.name: r for r in cam.lock_controls()}
    assert results["auto_exposure_off"].requested == 1.0  # V4L2's "manual" value
    assert all(r.accepted for r in results.values())
    assert results["white_balance_temperature"].read_back == 4600.0
    assert cam.settings()["focus"] == 30.0
    assert cam.describe()["backend"] == "V4L2"
    frame = cam.read()
    assert frame is not None
    assert frame.shape == (H, W, 3)
    cam.close()
    assert dev.released


def test_camera_lock_reports_refused_controls() -> None:
    dev = FakeDevice("AVFOUNDATION", supported=())
    cam = OpenCVCamera(0, (1280, 720), open_device=lambda _i: dev)
    results = {r.name: r for r in cam.lock_controls()}
    assert results["auto_exposure_off"].requested == 0.25
    assert not any(r.accepted for r in results.values())
    assert results["focus"].note == "camera reports no value"
    table = controls_table(list(results.values()))
    assert "auto_exposure_off" in table
    assert "no" in table
    assert "none" in controls_table([])


def test_camera_unavailable_and_read_failures() -> None:
    with pytest.raises(CameraUnavailableError, match="could not be opened"):
        OpenCVCamera(3, (640, 480), open_device=lambda _i: FakeDevice(opened=False))
    cam = OpenCVCamera(0, (640, 480), open_device=lambda _i: FakeDevice(frames=0), max_failures=3)
    assert cam.read() is None
    assert cam.read() is None
    with pytest.raises(CameraUnavailableError, match="no frame 3 times"):
        cam.read()


def test_default_backend() -> None:
    assert _default_backend("darwin") == cv2.CAP_AVFOUNDATION
    assert _default_backend("linux") == cv2.CAP_V4L2
    assert _default_backend("win32") == cv2.CAP_ANY


# --- storage and the session loop -------------------------------------------------------------


def test_store_validates_and_counts_existing(tmp_path: Path) -> None:
    with pytest.raises(CaptureError, match="part name"):
        CaptureStore(tmp_path, "Bad Name")
    store = CaptureStore(tmp_path, "nut")
    s1 = store.save(textured(1), "good", None, 0)
    store.save(textured(2), "defect", "dent", 1)
    with pytest.raises(CaptureError, match="defect type"):
        store.save(textured(3), "defect", "Bad Type", 2)
    with pytest.raises(CaptureError, match="unknown class"):
        store.save(textured(3), "scrap", None, 2)
    again = CaptureStore(tmp_path, "nut")  # a second session counts what is on disk
    assert dict(again.counts) == {"good": 1, "defect/dent": 1}
    assert (again.n_good, again.n_defect) == (1, 1)
    again.remove(s1)
    again.remove(s1)  # already gone: counts never go negative
    assert again.counts["good"] == 0
    assert s1.path.parts[:2] == ("raw", "good")


def test_run_capture_end_to_end(tmp_path: Path) -> None:
    frames = [textured(i) for i in range(6)]
    folder = write_frames(tmp_path / "frames", frames)
    store = CaptureStore(tmp_path / "own", "bracket")
    keys: list[int | str] = [
        *wait(2),  # warm-up
        " ",  # save before a class is chosen: refused
        *wait(3),  # baseline (first frame after the lock is not part of it)
        "g",
        " ",
        " ",
        " ",
        "d",
        *"scratch",
        13,
        " ",
        "u",
        "u",
        " ",
        "b",
        " ",  # band being re-measured: refused
        *wait(4),
        "q",
    ]
    display = ScriptedDisplay(keys)
    summary = run_capture(
        FileSource(folder), display, store, fast_config(), command="gutteil capture"
    )
    assert display.closed
    assert summary.saved == 5
    assert summary.undone == 2
    assert summary.counts == {"good": 2, "defect/scratch": 1}
    assert summary.band is not None
    assert len(list((store.raw / "good").glob("*.png"))) == 2
    assert len(list((store.raw / "defect" / "scratch").glob("*.png"))) == 1
    events = read_log(store.log_path)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "session_start"
    assert kinds[1] == "band_set"
    assert kinds.count("save") == 5
    assert kinds.count("undo") == 2
    assert kinds.count("band_set") == 2
    assert kinds[-1] == "session_end"
    start = events[0]
    assert start["frame_size"] == [W, H]
    assert start["source"]["kind"] == "image_folder"
    assert start["camera_controls"] == []
    saves = [e for e in events if e["event"] == "save"]
    assert saves[0]["class"] == "good"
    assert saves[0]["counts"] == {"good": 1}
    assert saves[3]["defect_type"] == "scratch"
    assert {"brightness", "sharpness", "contrast", "clipped_pct"} <= set(saves[0]["stats"])
    assert all(isinstance(e["in_band"], bool) for e in saves)
    # every remaining file is in the log with its hash
    for e in saves:
        p = store.part_dir / e["path"]
        undone = {u["path"] for u in events if u["event"] == "undo"}
        assert p.exists() != (e["path"] in undone)
    assert display.last is not None
    assert display.last.shape == (H, W, 3)


def test_same_placement_is_flagged(tmp_path: Path) -> None:
    folder = write_frames(tmp_path / "frames", [textured(7)])  # one frame: never moves
    store = CaptureStore(tmp_path / "own", "cap")
    display = ScriptedDisplay([*wait(6), "g", " ", " "])
    run_capture(FileSource(folder), display, store, fast_config(warmup_frames=1))
    saves = [e for e in read_log(store.log_path) if e["event"] == "save"]
    assert [e["placement_id"] for e in saves] == [0, 0]
    assert [e["same_placement"] for e in saves] == [False, True]


def test_overlay_shows_warnings_and_prompt(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path, "nut")
    c = Controller()
    press(c, ["d", "a"])
    band = QualityBand(90, 110, 100, 400, 3)
    frame = textured(1)
    out = render_overlay(
        frame, Rect(10, 10, 50, 50), FrameStats(30, 1, 10, 5.0), band, c, store, Targets(), "ok"
    )
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)
    plain = render_overlay(
        frame, Rect(10, 10, 50, 50), FrameStats(100, 1, 200, 0), None, c, store, Targets(), "ok"
    )
    assert plain.shape == frame.shape


def test_stopped_source_and_size_change(tmp_path: Path) -> None:
    class Stops:
        def __init__(self, frames: list[np.ndarray | None]) -> None:
            self.frames = frames

        def read(self) -> np.ndarray | None:
            return self.frames.pop(0) if self.frames else None

        def lock_controls(self) -> list[ControlResult]:
            return []

        def settings(self) -> dict[str, Any]:
            return {}

        def describe(self) -> dict[str, Any]:
            return {"kind": "test"}

        def close(self) -> None:
            pass

    store = CaptureStore(tmp_path, "nut")
    with pytest.raises(CameraUnavailableError, match="stopped"):
        run_capture(Stops([textured(0)]), ScriptedDisplay(wait(10)), store, fast_config())
    with pytest.raises(CameraUnavailableError, match="no frame"):
        run_capture(Stops([]), ScriptedDisplay([]), store, fast_config())
    small = textured(1, w=80, h=60)
    with pytest.raises(CaptureError, match="frame size changed"):
        run_capture(Stops([textured(0), small]), ScriptedDisplay(wait(5)), store, fast_config())


def test_parse_size() -> None:
    assert parse_size("1280x720") == (1280, 720)
    assert parse_size(" 640X480 ") == (640, 480)
    with pytest.raises(CaptureError):
        parse_size("1280*720")


def test_cli_capture_with_a_folder_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = write_frames(tmp_path / "frames", [textured(i) for i in range(4)])
    display = ScriptedDisplay([*wait(4), "g", " ", "q"])
    monkeypatch.setattr(cli, "make_display", lambda _title: display)
    root = tmp_path / "own"
    code = cli.main(
        [
            "capture",
            "--part",
            "washer",
            "--source",
            str(folder),
            "--root",
            str(root),
            "--warmup",
            "1",
            "--baseline",
            "2",
        ]
    )
    assert code == 0
    assert len(list((root / "washer" / "raw" / "good").glob("*.png"))) == 1
    bad = cli.main(["capture", "--part", "washer", "--size", "big", "--root", str(root)])
    assert bad == 1
