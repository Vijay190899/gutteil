"""Own-part data sets: the data contract and the fit / calibration / test split.

``gutteil capture`` writes ``<root>/<part>/raw/good/*.png``, ``raw/defect/<type>/*.png`` and an
append-only ``capture_log.jsonl``. ``gutteil own-split`` checks that layout against a contract
and splits it the way the VisA protocol does (docs/EVAL_PROTOCOL.md):

* every defective image goes to the test set;
* ``test_good`` good images are held out for testing;
* of the remaining good images, ``max(ceil(0.2 n), n_required)`` calibrate the threshold and
  the rest fit the memory bank.

Split-conformal calibration certifies a false-reject budget alpha only with
``n >= ceil(1/alpha) - 1`` calibration images; the policy here asks for one more as a margin,
which gives the 100 images for alpha = 1 % that the VisA split also uses, and 20 for 5 %.

Frames saved from one placement of a part are near-duplicates. The capture log gives each save
a placement id; whole placements are assigned to one split, so near-duplicates never straddle
fit and calibration (which would make calibration scores optimistic and break the guarantee).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from gutteil.calibration import min_calibration_size, min_pac_calibration_size
from gutteil.data.contracts import check_disjoint, file_sha256
from gutteil.data.splits import DEFAULT_CAL_FRACTION, calibration_size
from gutteil.errors import ChecksumMismatchError, DataContractError
from gutteil.logs import get_logger
from gutteil.tracking import git_sha, write_json

log = get_logger(__name__)

PART_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
DEFECT_TYPE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

MIN_FIT = 10
RECOMMENDED = {"fit": 200, "test_good": 50, "test_defect": 50}
PAC_DELTA = 0.10


def required_calibration(alpha: float) -> int:
    """Calibration images required for a budget ``alpha``: the minimum n plus one.

    100 for alpha = 1 %, 20 for alpha = 5 %.
    """
    return min_calibration_size(alpha) + 1


def recommended_good(alpha: float, cal_fraction: float = DEFAULT_CAL_FRACTION) -> int:
    """Good images to capture so the split leaves the recommended fit and test counts.

    350 for alpha = 1 % (50 test + 100 calibration + 200 fit), 300 for 5 % (50 test + 50
    calibration, the 20 % rule, + 200 fit).
    """
    required = required_calibration(alpha)
    n_rest = RECOMMENDED["fit"] + required
    while n_rest - calibration_size(n_rest, cal_fraction, required) < RECOMMENDED["fit"]:
        n_rest += 1
    return n_rest + RECOMMENDED["test_good"]


@dataclass(frozen=True, slots=True)
class OwnImage:
    """One captured image that passed the contract."""

    path: str  # relative to the part directory, POSIX separators
    label: int  # 0 = good, 1 = defective
    defect_type: str | None
    sha256: str
    placement: str  # cluster key: "<session>:<placement id>", or the path if not logged


@dataclass
class PartScan:
    """Result of checking one part directory against the contract."""

    images: list[OwnImage]
    size: tuple[int, int]
    warnings: list[str]


def read_capture_log(path: Path) -> dict[str, dict[str, Any]]:
    """Save events of files that are still meant to exist (undone saves removed), by path."""
    saves: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return saves
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataContractError(f"{path}:{line_no}: not valid JSON ({exc.msg})") from exc
        kind = event.get("event")
        if kind == "save":
            saves[str(event["path"])] = event
        elif kind == "undo":
            saves.pop(str(event["path"]), None)
    return saves


def _check_png(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as img:
            if img.format != "PNG":
                raise DataContractError(f"{path}: {img.format} data with a .png name")
            if img.mode != "RGB":
                raise DataContractError(f"{path}: mode {img.mode}, expected 8-bit RGB")
            img.load()  # decode fully: catches truncated files
            return int(img.size[0]), int(img.size[1])
    except (UnidentifiedImageError, OSError) as exc:
        raise DataContractError(f"{path}: not a readable PNG ({exc})") from exc


def _list_files(part_dir: Path) -> list[tuple[Path, int, str | None]]:
    """(path, label, defect type) for every image; raises on anything else under raw/."""
    raw = part_dir / "raw"
    if not raw.is_dir():
        raise DataContractError(f"{part_dir}: no raw/ directory (run gutteil capture first)")
    files: list[tuple[Path, int, str | None]] = []
    stray: list[str] = []

    def visible(folder: Path) -> list[Path]:
        return sorted(p for p in folder.iterdir() if not p.name.startswith("."))

    def add_pngs(folder: Path, label: int, dtype: str | None) -> None:
        for p in visible(folder):
            if p.is_file() and p.suffix == ".png":
                files.append((p, label, dtype))
            else:
                stray.append(p.relative_to(part_dir).as_posix())

    for entry in visible(raw):
        if entry.name == "good" and entry.is_dir():
            add_pngs(entry, 0, None)
        elif entry.name == "defect" and entry.is_dir():
            for d in visible(entry):
                if d.is_dir() and DEFECT_TYPE.match(d.name):
                    add_pngs(d, 1, d.name)
                else:
                    stray.append(d.relative_to(part_dir).as_posix())
        else:
            stray.append(entry.relative_to(part_dir).as_posix())
    if stray:
        raise DataContractError(
            f"{len(stray)} unexpected entries under raw/ (only good/*.png and "
            f"defect/<type>/*.png are allowed), e.g. {stray[0]}"
        )
    if not files:
        raise DataContractError(f"{part_dir}: no images under raw/")
    return files


def scan_part(part_dir: Path) -> PartScan:
    """Check the layout, every image and the capture log of one part.

    Raises ``DataContractError`` (bad layout, unreadable or duplicate images, mixed sizes) or
    ``ChecksumMismatchError`` (a file changed after the capture log recorded it).
    """
    files = _list_files(part_dir)
    logged = read_capture_log(part_dir / "capture_log.jsonl")
    warnings: list[str] = []
    images: list[OwnImage] = []
    sizes: Counter[tuple[int, int]] = Counter()
    by_hash: dict[str, str] = {}
    unlogged = 0
    for path, label, dtype in files:
        rel = path.relative_to(part_dir).as_posix()
        sizes[_check_png(path)] += 1
        digest = file_sha256(path)
        if digest in by_hash:
            raise DataContractError(f"{rel} has the same bytes as {by_hash[digest]}")
        by_hash[digest] = rel
        event = logged.get(rel)
        if event is None:
            unlogged += 1
            placement = rel
        else:
            if event.get("sha256") != digest:
                raise ChecksumMismatchError(f"{rel} changed after capture (sha256 differs)")
            placement = f"{event.get('session_id')}:{event.get('placement_id')}"
        images.append(OwnImage(rel, label, dtype, digest, placement))
    if len(sizes) > 1:
        detail = ", ".join(f"{w}x{h}: {n}" for (w, h), n in sizes.most_common())
        raise DataContractError(f"images of one part must share one size, found {detail}")
    if unlogged:
        warnings.append(
            f"{unlogged} images are not in capture_log.jsonl; each is treated as its own placement"
        )
    missing = sorted(set(logged) - {i.path for i in images})
    if missing:
        warnings.append(f"{len(missing)} logged saves are missing on disk, e.g. {missing[0]}")
    return PartScan(images, next(iter(sizes)), warnings)


def data_fingerprint(images: Sequence[OwnImage]) -> dict[str, Any]:
    """SHA-256 over the sorted (path, file hash) pairs, plus a 16-hex-digit short form."""
    lines = "\n".join(f"{i.path} {i.sha256}" for i in sorted(images, key=lambda i: i.path))
    full = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    return {"sha256": full, "combined": full[:16], "n_files": len(images)}


def _stable_seed(part: str, seed: int) -> list[int]:
    return [seed, int(hashlib.sha256(part.encode("utf-8")).hexdigest()[:8], 16)]


def _take(clusters: list[list[OwnImage]], start: int, need: int) -> tuple[list[OwnImage], int]:
    taken: list[OwnImage] = []
    i = start
    while i < len(clusters) and len(taken) < need:
        taken.extend(clusters[i])
        i += 1
    return taken, i


def own_split(
    part_dir: Path,
    *,
    alpha: float = 0.01,
    seed: int = 0,
    test_good: int = RECOMMENDED["test_good"],
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    command: str = "",
    out: Path | None = None,
) -> dict[str, Any]:
    """Check one part, split it and write ``splits/seed<seed>.json``; returns the payload."""
    part = part_dir.name
    if not PART_NAME.match(part):
        raise DataContractError(f"{part!r} is not a valid part name")
    if test_good < 0:
        raise ValueError("test_good must be >= 0")
    required = required_calibration(alpha)
    scan = scan_part(part_dir)
    good = [i for i in scan.images if i.label == 0]
    defects = [i for i in scan.images if i.label == 1]

    groups: dict[str, list[OwnImage]] = defaultdict(list)
    for img in good:
        groups[img.placement].append(img)
    keys = sorted(groups)
    rng = np.random.default_rng(_stable_seed(part, seed))
    clusters = [sorted(groups[keys[j]], key=lambda i: i.path) for j in rng.permutation(len(keys))]

    test, pos = _take(clusters, 0, test_good)
    n_rest = len(good) - len(test)
    needed = test_good + required + MIN_FIT
    if n_rest <= required:
        raise DataContractError(
            f"alpha = {alpha:g} needs {required} good calibration images; {part} has "
            f"{len(good)} good images, at least {needed} are needed ({test_good} test + "
            f"{required} calibration + {MIN_FIT} fit). Capture more good parts, or use a "
            f"larger alpha (5 % needs {required_calibration(0.05)} calibration images)."
        )
    n_cal = calibration_size(n_rest, cal_fraction, required)
    calibration, pos = _take(clusters, pos, n_cal)
    fit = [img for c in clusters[pos:] for img in c]
    if len(fit) < MIN_FIT:
        raise DataContractError(
            f"only {len(fit)} good images left to fit the model after {len(test)} test and "
            f"{len(calibration)} calibration images; at least {MIN_FIT} are needed "
            f"({needed} good images in total)"
        )
    test_all = sorted(test, key=lambda i: i.path) + sorted(defects, key=lambda i: i.path)
    check_disjoint(
        {
            "fit": (i.path for i in fit),
            "calibration": (i.path for i in calibration),
            "test": (i.path for i in test_all),
        }
    )
    check_disjoint(
        {
            "fit": (i.placement for i in fit),
            "calibration": (i.placement for i in calibration),
            "test": (i.placement for i in test),
        }
    )

    warnings = list(scan.warnings)
    if len(fit) < RECOMMENDED["fit"]:
        warnings.append(f"fit: {len(fit)} good images, {RECOMMENDED['fit']} recommended")
    if len(test) < RECOMMENDED["test_good"]:
        warnings.append(
            f"test: {len(test)} good images, {RECOMMENDED['test_good']} recommended to "
            "measure the false-reject rate"
        )
    if len(defects) < RECOMMENDED["test_defect"]:
        warnings.append(
            f"test: {len(defects)} defective images, {RECOMMENDED['test_defect']} recommended "
            "to measure the escape rate"
        )
    pac_n = min_pac_calibration_size(alpha, PAC_DELTA)
    notes = []
    if len(calibration) < pac_n:
        notes.append(
            f"{len(calibration)} calibration images give the marginal guarantee at alpha = "
            f"{alpha:g}; the calibration-conditional one (delta = {PAC_DELTA:g}) needs {pac_n}"
        )
    certified = [a for a in (0.01, 0.05) if len(calibration) >= required_calibration(a)]

    def rows(items: Sequence[OwnImage]) -> list[dict[str, Any]]:
        return [asdict(i) for i in sorted(items, key=lambda i: i.path)]

    defect_types = Counter(str(i.defect_type) for i in defects)
    payload: dict[str, Any] = {
        "meta": {
            "part": part,
            "command": command,
            "created_utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
        },
        "contract": {
            "image_size": list(scan.size),
            "n_images": len(scan.images),
            "checks": [
                "layout raw/good/*.png and raw/defect/<type>/*.png",
                "every file a readable 8-bit RGB PNG",
                "one image size per part",
                "no byte-identical files",
                "file hashes match capture_log.jsonl",
                "fit, calibration and test disjoint by file and by placement",
            ],
        },
        "fingerprint": data_fingerprint(scan.images),
        "policy": {
            "alpha": alpha,
            "required_calibration": required,
            "cal_fraction": cal_fraction,
            "test_good": test_good,
            "min_fit": MIN_FIT,
            "seed": seed,
            "recommended": dict(RECOMMENDED),
        },
        "counts": {
            "good": len(good),
            "fit": len(fit),
            "calibration": len(calibration),
            "test_good": len(test),
            "test_defect": len(defects),
            "defect_types": dict(sorted(defect_types.items())),
            "placements_good": len(keys),
        },
        "certified_alphas": certified,
        "warnings": warnings,
        "notes": notes,
        "splits": {
            "fit": rows(fit),
            "calibration": rows(calibration),
            "test": [asdict(i) for i in test_all],
        },
    }
    target = out or part_dir / "splits" / f"seed{seed}.json"
    write_json(target, payload)
    for w in warnings:
        log.warning("own_split_warning", extra={"part": part, "warning": w})
    log.info(
        "own_split_written",
        extra={"part": part, "path": str(target), **payload["counts"], "certified": certified},
    )
    return payload


def summary_lines(payload: dict[str, Any]) -> list[str]:
    """Human-readable summary of an own-split payload."""
    c = payload["counts"]
    alphas = ", ".join(f"{a:.0%}" for a in payload["certified_alphas"]) or "none"
    lines = [
        f"part {payload['meta']['part']}: {payload['contract']['n_images']} images, "
        f"{payload['contract']['image_size'][0]}x{payload['contract']['image_size'][1]}, "
        f"fingerprint {payload['fingerprint']['combined']}",
        f"fit {c['fit']} | calibration {c['calibration']} | test {c['test_good']} good + "
        f"{c['test_defect']} defective ({len(c['defect_types'])} defect types)",
        f"false-reject budgets that can be certified: {alphas}",
    ]
    lines += [f"warning: {w}" for w in payload["warnings"]]
    lines += [f"note: {n}" for n in payload["notes"]]
    return lines


def capture_targets(alpha: float = 0.01) -> tuple[int, int]:
    """(good, defective) images to aim for when capturing a part for budget ``alpha``."""
    return recommended_good(alpha), RECOMMENDED["test_defect"]
