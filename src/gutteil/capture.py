"""Capture station: photograph your own parts for a Gutteil data set.

``gutteil capture --part <name>`` opens a camera (or, for a dry run and in tests, a folder of
images or a video file) and shows a preview with

* a fixed placement rectangle where the part goes,
* live brightness and sharpness readouts (mean grey level and variance of the Laplacian inside
  the rectangle), with a warning when either leaves the band measured at session start,
* a running count towards the target numbers of good and defective images.

Keys: ``g`` sets the class to good, ``d`` sets it to defect and asks for a defect type (typed
into the window, Enter to confirm, Esc to cancel), space saves the frame, ``u`` undoes the
last save, ``b`` re-measures the band, ``q`` quits.

Frames are saved losslessly as PNG under ``<root>/<part>/raw/<class>[/<defect_type>]/`` and
every session start, save and undo is appended to ``<root>/<part>/capture_log.jsonl`` with
the camera settings, the frame statistics and the running count per class. The log is only
ever appended to; an undo deletes the file and records an ``undo`` event.

The camera path (``OpenCVCamera``) tries to lock exposure, white balance and focus and reports
which settings the camera accepted. It is exercised in tests through a fake capture device;
it has not been run against real camera hardware in this repository's test suite.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from gutteil.errors import GutteilError
from gutteil.logs import get_logger
from gutteil.owndata import DEFECT_TYPE, PART_NAME, capture_targets

log = get_logger(__name__)

Frame = npt.NDArray[np.uint8]  # H x W x 3, BGR channel order (OpenCV's)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")

KEY_ENTER = (10, 13)
KEY_ESC = 27
KEY_BACKSPACE = (8, 127)
KEY_SPACE = 32


class CaptureError(GutteilError):
    """The capture session cannot continue (bad arguments, unreadable source)."""

    code = "capture_error"


class CameraUnavailableError(CaptureError):
    """The camera could not be opened or stopped delivering frames."""

    code = "camera_unavailable"


# --------------------------------------------------------------------------------------------
# Frame statistics, placement rectangle and the quality band
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rect:
    """Axis-aligned rectangle in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    def crop(self, frame: Frame) -> Frame:
        """The part of ``frame`` inside the rectangle."""
        return frame[self.y : self.y + self.h, self.x : self.x + self.w]


def placement_rect(width: int, height: int, fraction: float = 0.8) -> Rect:
    """Centred square whose side is ``fraction`` of the shorter frame side.

    The model works on square inputs; a square placement area keeps the part's aspect ratio
    if frames are later cropped to it.
    """
    if not 0.1 <= fraction <= 1.0:
        raise CaptureError(f"rect fraction must be in [0.1, 1], got {fraction}")
    side = round(min(width, height) * fraction)
    return Rect((width - side) // 2, (height - side) // 2, side, side)


@dataclass(frozen=True, slots=True)
class FrameStats:
    """Image-quality readouts inside the placement rectangle."""

    brightness: float  # mean grey level, 0-255
    contrast: float  # standard deviation of the grey level
    sharpness: float  # variance of the Laplacian (higher = more edges in focus)
    clipped_pct: float  # share of pixels at 250 or above (glare, overexposure), in %


def _grey(frame: Frame) -> npt.NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def frame_stats(frame: Frame, rect: Rect) -> FrameStats:
    """Brightness, contrast, sharpness and clipping inside ``rect``."""
    grey = _grey(rect.crop(frame))
    lap = np.asarray(cv2.Laplacian(grey, cv2.CV_64F), dtype=np.float64)
    return FrameStats(
        brightness=float(grey.mean()),
        contrast=float(grey.std()),
        sharpness=float(lap.var()),
        clipped_pct=float((grey >= 250).mean() * 100.0),
    )


@dataclass(frozen=True, slots=True)
class QualityBand:
    """Acceptable brightness and sharpness, measured on the frames at session start."""

    brightness_low: float
    brightness_high: float
    sharpness_low: float
    sharpness_high: float
    baseline_frames: int

    @classmethod
    def from_baseline(
        cls, stats: Sequence[FrameStats], brightness_tol: float, sharpness_factor: float
    ) -> QualityBand:
        """Band around the median of ``stats``: brightness +- tol, sharpness within a factor."""
        if not stats:
            raise CaptureError("no frames to measure the quality band on")
        if brightness_tol <= 0 or sharpness_factor <= 1:
            raise CaptureError("brightness_tol must be > 0 and sharpness_factor > 1")
        b = float(np.median([s.brightness for s in stats]))
        s = float(np.median([s.sharpness for s in stats]))
        return cls(
            brightness_low=b - brightness_tol,
            brightness_high=b + brightness_tol,
            sharpness_low=s / sharpness_factor,
            sharpness_high=s * sharpness_factor,
            baseline_frames=len(stats),
        )

    def warnings(self, s: FrameStats) -> list[str]:
        """What is out of band for ``s`` (empty list: in band)."""
        out: list[str] = []
        if s.brightness < self.brightness_low:
            out.append("too dark")
        elif s.brightness > self.brightness_high:
            out.append("too bright")
        if s.sharpness < self.sharpness_low:
            out.append("blurred")
        elif s.sharpness > self.sharpness_high:
            out.append("sharpness jump")
        return out


class PlacementTracker:
    """Notices when a part was not moved between two saves.

    Consecutive frames of one placement are near-duplicates. Each save gets a placement id;
    the id changes only when the thumbnail inside the rectangle differs from the previous
    save's by at least ``threshold`` grey levels (mean absolute difference at 64 x 64).
    ``gutteil own-split`` keeps all frames of one placement in the same split. The threshold
    is a heuristic, not tuned on real captures.
    """

    def __init__(self, threshold: float = 2.0) -> None:
        self.threshold = threshold
        self._next_id = 0
        self._history: list[tuple[npt.NDArray[np.float32], int]] = []

    @staticmethod
    def thumbnail(frame: Frame, rect: Rect) -> npt.NDArray[np.float32]:
        """64 x 64 grey thumbnail of the rectangle."""
        small = cv2.resize(_grey(rect.crop(frame)), (64, 64), interpolation=cv2.INTER_AREA)
        return np.asarray(small, dtype=np.float32)

    def assign(self, thumb: npt.NDArray[np.float32]) -> tuple[int, bool, float | None]:
        """Placement id for a new save, whether it repeats the last placement, and the diff."""
        diff: float | None = None
        if self._history:
            last_thumb, last_id = self._history[-1]
            diff = float(np.abs(thumb - last_thumb).mean())
            if diff < self.threshold:
                self._history.append((thumb, last_id))
                return last_id, True, diff
        pid = self._next_id
        self._next_id += 1
        self._history.append((thumb, pid))
        return pid, False, diff

    def forget_last(self) -> None:
        """Undo the most recent ``assign`` (ids are never reused)."""
        if self._history:
            self._history.pop()


# --------------------------------------------------------------------------------------------
# Frame sources: a camera, or a folder / video file standing in for one
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ControlResult:
    """Outcome of one attempt to set a camera property."""

    name: str
    requested: float
    set_returned: bool
    read_back: float
    accepted: bool
    note: str = ""


class FrameSource(Protocol):
    """Anything that delivers BGR frames: a camera, an image folder, a video file."""

    def read(self) -> Frame | None:
        """Next frame, or ``None`` if none could be read."""

    def lock_controls(self) -> list[ControlResult]:
        """Try to fix exposure, white balance and focus; report what was accepted."""

    def settings(self) -> dict[str, Any]:
        """Current camera settings as reported by the device (empty for files)."""

    def describe(self) -> dict[str, Any]:
        """Static description for the capture log."""

    def close(self) -> None:
        """Release the device or file."""


class VideoCaptureLike(Protocol):
    """The part of ``cv2.VideoCapture`` this module uses (a fake one stands in for tests)."""

    def isOpened(self) -> bool:  # noqa: N802  # OpenCV's name
        """Whether the device opened."""

    def read(self) -> tuple[bool, Any]:
        """Grab and decode the next frame."""

    def set(self, prop: int, value: float) -> bool:
        """Set a property; True if the backend accepted the call."""

    def get(self, prop: int) -> float:
        """Read a property back."""

    def getBackendName(self) -> str:  # noqa: N802  # OpenCV's name
        """Name of the video I/O backend."""

    def release(self) -> None:
        """Close the device."""


def _default_backend(platform_name: str = sys.platform) -> int:
    """AVFoundation on macOS, V4L2 on Linux, OpenCV's choice elsewhere."""
    backends = {"darwin": cv2.CAP_AVFOUNDATION, "linux": cv2.CAP_V4L2}
    return int(backends.get(platform_name, cv2.CAP_ANY))


def _open_device(index: int) -> VideoCaptureLike:  # pragma: no cover - needs a camera
    return cv2.VideoCapture(index, _default_backend())


SETTINGS_PROPS: dict[str, int] = {
    "frame_width": int(cv2.CAP_PROP_FRAME_WIDTH),
    "frame_height": int(cv2.CAP_PROP_FRAME_HEIGHT),
    "fps": int(cv2.CAP_PROP_FPS),
    "auto_exposure": int(cv2.CAP_PROP_AUTO_EXPOSURE),
    "exposure": int(cv2.CAP_PROP_EXPOSURE),
    "gain": int(cv2.CAP_PROP_GAIN),
    "auto_white_balance": int(cv2.CAP_PROP_AUTO_WB),
    "white_balance_temperature": int(cv2.CAP_PROP_WB_TEMPERATURE),
    "autofocus": int(cv2.CAP_PROP_AUTOFOCUS),
    "focus": int(cv2.CAP_PROP_FOCUS),
}


class OpenCVCamera:
    """A camera opened through OpenCV, with best-effort locking of the automatic controls.

    Which properties a camera honours depends on the camera, the driver and OpenCV's backend
    (AVFoundation on macOS exposes few; V4L2 on Linux exposes most UVC controls). Every
    attempt is read back, and ``lock_controls`` reports exactly what was accepted.
    """

    def __init__(
        self,
        index: int,
        size: tuple[int, int],
        open_device: Callable[[int], VideoCaptureLike] | None = None,
        max_failures: int = 50,
    ) -> None:
        self.index = index
        self.requested_size = size
        self.cap = (open_device or _open_device)(index)
        if not self.cap.isOpened():
            hint = (
                " On macOS, allow camera access for your terminal app in System Settings >"
                " Privacy & Security > Camera, then run the command again."
                if sys.platform == "darwin"
                else ""
            )
            raise CameraUnavailableError(f"camera {index} could not be opened.{hint}")
        self.max_failures = max_failures
        self._failures = 0
        self.size_results = [
            self._try("frame_width", SETTINGS_PROPS["frame_width"], float(size[0])),
            self._try("frame_height", SETTINGS_PROPS["frame_height"], float(size[1])),
        ]

    def _try(self, name: str, prop: int, value: float, note: str = "") -> ControlResult:
        ok = bool(self.cap.set(prop, value))
        back = float(self.cap.get(prop))
        tol = max(1e-6, 1e-3 * abs(value))
        return ControlResult(name, value, ok, back, ok and abs(back - value) <= tol, note)

    def read(self) -> Frame | None:
        """Next frame; raises after ``max_failures`` failed reads in a row."""
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._failures += 1
            if self._failures >= self.max_failures:
                raise CameraUnavailableError(
                    f"camera {self.index} delivered no frame {self._failures} times in a row"
                )
            return None
        self._failures = 0
        return np.asarray(frame, dtype=np.uint8)

    def lock_controls(self) -> list[ControlResult]:
        """Switch off auto exposure, auto white balance and autofocus at their current values.

        Called after the automatic controls had time to settle on the scene: each value the
        camera reports is written back as a fixed setting. Backends disagree on the value that
        means "manual exposure" (V4L2: 1; DirectShow/MSMF: 0.25), so the backend decides it.
        """
        backend = self.cap.getBackendName().upper()
        manual_ae = 1.0 if backend == "V4L2" else 0.25
        results = [
            self._try("auto_exposure_off", SETTINGS_PROPS["auto_exposure"], manual_ae, backend)
        ]
        results.append(self._pin("exposure"))
        results.append(self._try("auto_white_balance_off", SETTINGS_PROPS["auto_white_balance"], 0))
        results.append(self._pin("white_balance_temperature"))
        results.append(self._try("autofocus_off", SETTINGS_PROPS["autofocus"], 0.0))
        results.append(self._pin("focus"))
        return results

    def _pin(self, name: str) -> ControlResult:
        prop = SETTINGS_PROPS[name]
        current = float(self.cap.get(prop))
        if current <= 0 and name != "exposure":  # exposure is often a negative log2 value
            return ControlResult(name, current, False, current, False, "camera reports no value")
        return self._try(name, prop, current, "pinned at the settled value")

    def settings(self) -> dict[str, Any]:
        """Read back every tracked property."""
        return {name: float(self.cap.get(prop)) for name, prop in SETTINGS_PROPS.items()}

    def describe(self) -> dict[str, Any]:
        """Device index, backend and the requested/accepted frame size."""
        return {
            "kind": "camera",
            "index": self.index,
            "backend": self.cap.getBackendName(),
            "requested_size": list(self.requested_size),
            "size_results": [asdict(r) for r in self.size_results],
        }

    def close(self) -> None:
        """Release the camera."""
        self.cap.release()


class FileSource:
    """Frames from an image folder (sorted by name) or a video file, looped like a live feed.

    Used for dry runs without a camera and by the test suite.
    """

    def __init__(self, path: Path, loop: bool = True) -> None:
        self.path = path
        self.loop = loop
        self._video: Any = None
        self._images: list[Path] = []
        self._pos = 0
        if path.is_dir():
            self._images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if not self._images:
                raise CaptureError(f"{path}: no images ({', '.join(IMAGE_SUFFIXES)})")
        elif path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            self._video = cv2.VideoCapture(str(path))
            if not self._video.isOpened():
                raise CaptureError(f"{path}: video could not be opened")
        else:
            raise CaptureError(f"{path}: not an image folder or a video file")

    def read(self) -> Frame | None:
        """Next frame; wraps around at the end when looping, else ``None``."""
        if self._video is not None:
            ok, frame = self._video.read()
            if not ok and self.loop:
                self._video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._video.read()
            return np.asarray(frame, dtype=np.uint8) if ok else None
        if self._pos >= len(self._images):
            if not self.loop:
                return None
            self._pos = 0
        img = cv2.imread(str(self._images[self._pos]), cv2.IMREAD_COLOR)
        self._pos += 1
        if img is None:
            raise CaptureError(f"{self._images[self._pos - 1]}: not a readable image")
        return np.asarray(img, dtype=np.uint8)

    def lock_controls(self) -> list[ControlResult]:
        """A file has no camera controls."""
        return []

    def settings(self) -> dict[str, Any]:
        """A file has no camera settings."""
        return {}

    def describe(self) -> dict[str, Any]:
        """Path and kind of the stand-in source."""
        kind = "video_file" if self._video is not None else "image_folder"
        return {"kind": kind, "path": str(self.path)}

    def close(self) -> None:
        """Release the video file, if any."""
        if self._video is not None:
            self._video.release()


# --------------------------------------------------------------------------------------------
# Storage and the append-only capture log
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SavedFrame:
    """One frame written to disk in this session."""

    path: Path  # relative to the part directory
    sha256: str
    label: str
    defect_type: str | None
    placement_id: int


def class_key(label: str, defect_type: str | None) -> str:
    """Counter key: ``good`` or ``defect/<type>``."""
    return "good" if label == "good" else f"defect/{defect_type}"


def utc_stamp(now: datetime | None = None) -> str:
    """Sortable UTC timestamp with microseconds, safe as a file name."""
    return (now or datetime.now(tz=UTC)).strftime("%Y%m%dT%H%M%S_%fZ")


class CaptureStore:
    """The on-disk layout of one part: ``raw/`` images and ``capture_log.jsonl``."""

    def __init__(self, root: Path, part: str) -> None:
        if not PART_NAME.match(part):
            raise CaptureError(
                f"part name {part!r} must be lower-case letters, digits, '_' or '-' (max 48)"
            )
        self.part = part
        self.part_dir = root / part
        self.raw = self.part_dir / "raw"
        self.log_path = self.part_dir / "capture_log.jsonl"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.counts: Counter[str] = self._scan()

    def _scan(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        good = self.raw / "good"
        if good.is_dir():
            counts["good"] = sum(1 for p in good.glob("*.png"))
        defect = self.raw / "defect"
        if defect.is_dir():
            for d in sorted(p for p in defect.iterdir() if p.is_dir()):
                counts[f"defect/{d.name}"] = sum(1 for p in d.glob("*.png"))
        return counts

    @property
    def n_good(self) -> int:
        """Good images on disk."""
        return self.counts["good"]

    @property
    def n_defect(self) -> int:
        """Defective images on disk, all types."""
        return sum(n for k, n in self.counts.items() if k.startswith("defect/"))

    def save(
        self, frame: Frame, label: str, defect_type: str | None, placement_id: int
    ) -> SavedFrame:
        """Write ``frame`` as PNG (atomically) and update the counts."""
        if label not in ("good", "defect"):
            raise CaptureError(f"unknown class {label!r}")
        if label == "defect" and (defect_type is None or not DEFECT_TYPE.match(defect_type)):
            raise CaptureError(f"invalid defect type {defect_type!r}")
        folder = self.raw / "good" if label == "good" else self.raw / "defect" / str(defect_type)
        folder.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            raise CaptureError("frame could not be encoded as PNG")
        data = buf.tobytes()
        stamp = utc_stamp()
        target = folder / f"{stamp}.png"
        n = 1
        while target.exists():
            target = folder / f"{stamp}-{n}.png"
            n += 1
        tmp = target.with_suffix(".png.part")
        tmp.write_bytes(data)
        tmp.rename(target)
        self.counts[class_key(label, defect_type)] += 1
        return SavedFrame(
            target.relative_to(self.part_dir),
            hashlib.sha256(data).hexdigest(),
            label,
            defect_type,
            placement_id,
        )

    def remove(self, saved: SavedFrame) -> None:
        """Delete a frame saved in this session (undo) and update the counts."""
        path = self.part_dir / saved.path
        if path.exists():
            path.unlink()
        key = class_key(saved.label, saved.defect_type)
        self.counts[key] = max(0, self.counts[key] - 1)

    def append_log(self, event: dict[str, Any]) -> None:
        """Append one JSON line and flush it to disk."""
        line = json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n"
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


# --------------------------------------------------------------------------------------------
# Keys and session state
# --------------------------------------------------------------------------------------------


class Action(StrEnum):
    """What the main loop must do after a key press."""

    NONE = "none"
    SAVE = "save"
    UNDO = "undo"
    REBASELINE = "rebaseline"
    QUIT = "quit"


class Mode(StrEnum):
    """Normal key handling, or typing a defect type."""

    NORMAL = "normal"
    TYPING = "typing"


TYPABLE = set("abcdefghijklmnopqrstuvwxyz0123456789_-")


@dataclass
class Controller:
    """Turns key codes into actions; owns the current class and the defect-type prompt."""

    label: str | None = None
    defect_type: str | None = None
    mode: Mode = Mode.NORMAL
    typed: str = ""
    message: str = "press g (good) or d (defect), then space to save"
    last_defect_type: str | None = None

    def handle(self, key: int) -> Action:
        """Process one key code (-1 means no key)."""
        if key < 0:
            return Action.NONE
        key &= 0xFF
        if self.mode is Mode.TYPING:
            return self._typing(key)
        ch = chr(key) if 32 <= key < 127 else ""
        simple = {"u": Action.UNDO, "b": Action.REBASELINE, "q": Action.QUIT}
        if ch in simple:
            return simple[ch]
        if ch == "g":
            self.label, self.defect_type = "good", None
            self.message = "class: good"
        elif ch == "d":
            self.mode, self.typed = Mode.TYPING, ""
            hint = f" (Enter alone = {self.last_defect_type})" if self.last_defect_type else ""
            self.message = f"type the defect type, Enter to confirm, Esc to cancel{hint}"
        elif key == KEY_SPACE:
            if self.label is not None:
                return Action.SAVE
            self.message = "press g or d first"
        return Action.NONE

    def _typing(self, key: int) -> Action:
        if key in KEY_ENTER:
            name = self.typed or (self.last_defect_type or "")
            if not DEFECT_TYPE.match(name):
                self.message = (
                    "defect type: letters, digits, '_' or '-', starting with a letter or digit"
                )
                return Action.NONE
            self.label, self.defect_type, self.last_defect_type = "defect", name, name
            self.mode, self.typed = Mode.NORMAL, ""
            self.message = f"class: defect/{name}"
        elif key == KEY_ESC:
            self.mode, self.typed = Mode.NORMAL, ""
            self.message = "defect type cancelled"
        elif key in KEY_BACKSPACE:
            self.typed = self.typed[:-1]
        else:
            ch = chr(key).lower() if 32 <= key < 127 else ""
            if ch == " ":
                ch = "_"
            if ch in TYPABLE and len(self.typed) < 32:
                self.typed += ch
        return Action.NONE

    @property
    def class_label(self) -> str:
        """Current class for display."""
        if self.label is None:
            return "-"
        return "good" if self.label == "good" else f"defect/{self.defect_type}"


# --------------------------------------------------------------------------------------------
# Display and overlay
# --------------------------------------------------------------------------------------------


class Display(Protocol):
    """Where the preview goes and where key presses come from."""

    def show(self, image: Frame) -> None:
        """Show one annotated frame."""

    def poll_key(self, wait_ms: int) -> int:
        """Key code pressed during the last ``wait_ms`` milliseconds, or -1."""

    def close(self) -> None:
        """Close the window."""


class WindowDisplay:  # pragma: no cover - needs a screen; exercised on the owner's machine
    """An OpenCV HighGUI window."""

    def __init__(self, title: str) -> None:
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def show(self, image: Frame) -> None:
        """Draw the frame."""
        cv2.imshow(self.title, image)

    def poll_key(self, wait_ms: int) -> int:
        """Pump the GUI event loop and return the key, if any."""
        return int(cv2.waitKey(max(1, wait_ms)))

    def close(self) -> None:
        """Destroy the window."""
        cv2.destroyWindow(self.title)


@dataclass(frozen=True, slots=True)
class Targets:
    """How many images to collect for a part (see docs/runbooks/capture.md).

    The default is the recommendation for alpha = 1 %: 200 fit + 100 calibration + 50 test
    good images, and 50 defective images.
    """

    good: int = capture_targets(0.01)[0]
    defect: int = capture_targets(0.01)[1]


GREEN = (80, 200, 80)
ORANGE = (40, 150, 245)
RED = (60, 60, 230)
WHITE = (240, 240, 240)
GREY = (170, 170, 170)


def render_overlay(
    frame: Frame,
    rect: Rect,
    stats: FrameStats,
    band: QualityBand | None,
    controller: Controller,
    store: CaptureStore,
    targets: Targets,
    status: str,
) -> Frame:
    """The preview: rectangle, readouts, warnings, counts, prompt and key help."""
    out = frame.copy()
    h = out.shape[0]
    warn = band.warnings(stats) if band else []
    colour = ORANGE if warn else GREEN
    cv2.rectangle(out, (rect.x, rect.y), (rect.x + rect.w, rect.y + rect.h), colour, 2)
    scale = max(0.4, h / 720 * 0.6)
    thick = 1 if scale < 0.6 else 2
    step = int(30 * scale / 0.6)
    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"part {store.part} | class {controller.class_label} | {status}", WHITE),
        (
            f"good {store.n_good}/{targets.good}   defect {store.n_defect}/{targets.defect}",
            WHITE,
        ),
    ]
    if band is None:
        lines.append((f"brightness {stats.brightness:.0f}   sharpness {stats.sharpness:.0f}", GREY))
    else:
        lines.append(
            (
                f"brightness {stats.brightness:.0f} [{band.brightness_low:.0f}-"
                f"{band.brightness_high:.0f}]   sharpness {stats.sharpness:.0f} "
                f"[{band.sharpness_low:.0f}-{band.sharpness_high:.0f}]",
                WHITE,
            )
        )
    if warn:
        lines.append(("WARNING: " + ", ".join(warn), RED))
    if stats.clipped_pct >= 1.0:
        lines.append((f"glare: {stats.clipped_pct:.1f} % of pixels clipped", ORANGE))
    if controller.mode is Mode.TYPING:
        lines.append((f"defect type: {controller.typed}_", ORANGE))
    if controller.message:
        lines.append((controller.message, GREY))
    panel_h = step * len(lines) + step // 2
    shade = out[0:panel_h, :].astype(np.float32) * 0.35
    out[0:panel_h, :] = shade.astype(np.uint8)
    for i, (text, col) in enumerate(lines):
        cv2.putText(
            out,
            text,
            (10, step * (i + 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            col,
            thick,
            cv2.LINE_AA,
        )
    helptext = "g good | d defect | space save | u undo | b re-measure band | q quit"
    cv2.putText(
        out,
        helptext,
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale * 0.85,
        WHITE,
        thick,
        cv2.LINE_AA,
    )
    return out


# --------------------------------------------------------------------------------------------
# The session loop
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CaptureConfig:
    """Settings of one capture session."""

    rect_fraction: float = 0.8
    brightness_tol: float = 15.0
    sharpness_factor: float = 1.5
    warmup_frames: int = 30
    baseline_frames: int = 10
    lock: bool = True
    targets: Targets = field(default_factory=Targets)
    same_placement_diff: float = 2.0
    max_fps: float = 30.0  # throttle for file sources; 0 = no throttle


@dataclass
class CaptureSummary:
    """What a session did."""

    session_id: str
    saved: int
    undone: int
    counts: dict[str, int]
    controls: list[ControlResult]
    band: QualityBand | None
    frames_shown: int


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="milliseconds")


def _first_frame(source: FrameSource, attempts: int = 100) -> Frame:
    for _ in range(attempts):
        frame = source.read()
        if frame is not None:
            return frame
    raise CameraUnavailableError("the source delivered no frame")


def _frames(source: FrameSource) -> Iterator[Frame | None]:
    while True:
        yield source.read()


class CaptureSession:
    """One run of the capture loop: phases, saves, undos and the log events they write."""

    def __init__(
        self,
        source: FrameSource,
        display: Display,
        store: CaptureStore,
        config: CaptureConfig,
        command: str = "",
    ) -> None:
        self.source, self.display, self.store, self.config = source, display, store, config
        self.command = command
        self.session_id = uuid.uuid4().hex[:12]
        self.controller = Controller()
        self.tracker = PlacementTracker(config.same_placement_diff)
        self.stack: list[SavedFrame] = []
        self.baseline: list[FrameStats] = []
        self.band: QualityBand | None = None
        self.controls: list[ControlResult] = []
        self.saved = self.undone = self.shown = 0
        self.started = False
        self.frame = _first_frame(source)
        self.height, self.width = self.frame.shape[:2]
        self.rect = placement_rect(self.width, self.height, config.rect_fraction)

    def _log(self, event: str, **fields: Any) -> None:
        self.store.append_log(
            {"event": event, "ts": _now(), "session_id": self.session_id, **fields}
        )

    def _start(self) -> None:
        """Lock the camera after warm-up and write the session_start event."""
        self.controls = self.source.lock_controls() if self.config.lock else []
        cfg = self.config
        self._log(
            "session_start",
            part=self.store.part,
            command=self.command,
            source=self.source.describe(),
            frame_size=[self.width, self.height],
            placement_rect=asdict(self.rect),
            camera_controls=[asdict(c) for c in self.controls],
            camera_settings=self.source.settings(),
            config={
                "brightness_tol": cfg.brightness_tol,
                "sharpness_factor": cfg.sharpness_factor,
                "warmup_frames": cfg.warmup_frames,
                "baseline_frames": cfg.baseline_frames,
                "same_placement_diff": cfg.same_placement_diff,
                "lock": cfg.lock,
            },
            targets=asdict(cfg.targets),
            counts=dict(self.store.counts),
            opencv=cv2.__version__,
            platform=platform.platform(),
        )
        self.started = True

    def _phase(self, stats: FrameStats) -> str:
        """Advance warm-up -> lock -> baseline -> ready; returns the status text."""
        cfg = self.config
        if self.shown < cfg.warmup_frames:
            return f"settling {self.shown + 1}/{cfg.warmup_frames}"
        if self.band is not None:
            return "ready"
        if not self.started:
            self._start()  # the frame after the lock is the first baseline frame
            return "measuring band"
        self.baseline.append(stats)
        if len(self.baseline) >= cfg.baseline_frames:
            self.band = QualityBand.from_baseline(
                self.baseline, cfg.brightness_tol, cfg.sharpness_factor
            )
            self._log("band_set", band=asdict(self.band))
            self.controller.message = "band set; " + self.controller.message
            return "ready"
        return f"measuring band {len(self.baseline)}/{cfg.baseline_frames}"

    def _save(self, stats: FrameStats) -> None:
        if self.band is None:
            self.controller.message = "wait until the band is measured"
            return
        pid, same, diff = self.tracker.assign(PlacementTracker.thumbnail(self.frame, self.rect))
        saved = self.store.save(
            self.frame, str(self.controller.label), self.controller.defect_type, pid
        )
        self.stack.append(saved)
        self.saved += 1
        warnings = self.band.warnings(stats)
        self._log(
            "save",
            seq=self.saved,
            **{"class": saved.label},
            defect_type=saved.defect_type,
            path=saved.path.as_posix(),
            sha256=saved.sha256,
            frame_size=[self.width, self.height],
            stats=asdict(stats),
            warnings=warnings,
            in_band=not warnings,
            placement_id=pid,
            same_placement=same,
            placement_diff=diff,
            camera_settings=self.source.settings(),
            counts=dict(self.store.counts),
        )
        note = " (part not moved since the last save)" if same else ""
        flag = f" - {', '.join(warnings)}" if warnings else ""
        self.controller.message = f"saved {saved.path.name}{flag}{note}"

    def _undo(self) -> None:
        if not self.stack:
            self.controller.message = "nothing to undo in this session"
            return
        last = self.stack.pop()
        self.store.remove(last)
        self.tracker.forget_last()
        self.undone += 1
        self._log(
            "undo",
            path=last.path.as_posix(),
            sha256=last.sha256,
            counts=dict(self.store.counts),
        )
        self.controller.message = f"removed {last.path.name}"

    def _next_frame(self, frames: Iterator[Frame | None]) -> Frame:
        for _ in range(100):
            frame = next(frames)
            if frame is not None:
                if frame.shape[:2] != (self.height, self.width):
                    raise CaptureError(
                        f"frame size changed from {self.width}x{self.height} to "
                        f"{frame.shape[1]}x{frame.shape[0]}"
                    )
                return frame
        raise CameraUnavailableError("the source stopped delivering frames")

    def step(self, frames: Iterator[Frame | None]) -> bool:
        """Show one frame and act on one key; False once the user quits."""
        if self.shown > 0:
            self.frame = self._next_frame(frames)
        stats = frame_stats(self.frame, self.rect)
        status = self._phase(stats)
        self.display.show(
            render_overlay(
                self.frame,
                self.rect,
                stats,
                self.band,
                self.controller,
                self.store,
                self.config.targets,
                status,
            )
        )
        self.shown += 1
        action = self.controller.handle(self.display.poll_key(1))
        if action is Action.QUIT:
            return False
        if action is Action.REBASELINE:
            self.band, self.baseline = None, []
            self.controller.message = "re-measuring the band"
        elif action is Action.SAVE:
            self._save(stats)
        elif action is Action.UNDO:
            self._undo()
        return True

    def run(self) -> CaptureSummary:
        """Loop until ``q``; always writes session_end and releases the source and window."""
        min_dt = 1.0 / self.config.max_fps if self.config.max_fps > 0 else 0.0
        frames = _frames(self.source)
        try:
            while True:
                t0 = time.perf_counter()
                if not self.step(frames):
                    break
                spare = min_dt - (time.perf_counter() - t0)
                if spare > 0:
                    time.sleep(spare)
        finally:
            if self.started:
                self._log(
                    "session_end",
                    saved=self.saved,
                    undone=self.undone,
                    counts=dict(self.store.counts),
                )
            self.source.close()
            self.display.close()
        return CaptureSummary(
            self.session_id,
            self.saved,
            self.undone,
            dict(self.store.counts),
            self.controls,
            self.band,
            self.shown,
        )


def run_capture(
    source: FrameSource,
    display: Display,
    store: CaptureStore,
    config: CaptureConfig,
    *,
    command: str = "",
) -> CaptureSummary:
    """Preview, measure the band, then save labelled frames until ``q``."""
    return CaptureSession(source, display, store, config, command).run()


def parse_size(text: str) -> tuple[int, int]:
    """``"1280x720"`` -> (1280, 720)."""
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", text.strip().lower())
    if not m:
        raise CaptureError(f"size must look like 1280x720, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def controls_table(controls: Sequence[ControlResult]) -> str:
    """Plain-text report of which camera settings were accepted."""
    if not controls:
        return "camera controls: none (file source or --no-lock)"
    rows = [f"{'control':<28}{'requested':>12}{'set()':>8}{'read back':>12}  accepted"]
    for c in controls:
        rows.append(
            f"{c.name:<28}{c.requested:>12.4g}{('yes' if c.set_returned else 'no'):>8}"
            f"{c.read_back:>12.4g}  {'yes' if c.accepted else 'no'}"
            + (f"  ({c.note})" if c.note else "")
        )
    return "\n".join(rows)
