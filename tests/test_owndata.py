"""Own-part data contract and split (``gutteil own-split``) on small synthetic captures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from gutteil import cli
from gutteil.errors import ChecksumMismatchError, DataContractError
from gutteil.owndata import (
    capture_targets,
    data_fingerprint,
    own_split,
    read_capture_log,
    recommended_good,
    required_calibration,
    scan_part,
    summary_lines,
)


def png(path: Path, seed: int, size: tuple[int, int] = (24, 16), mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(seed)
    shape = (size[1], size[0], 3) if mode == "RGB" else (size[1], size[0])
    Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8)).save(path, format="PNG")
    return path.read_bytes()


def make_part(
    root: Path,
    part: str = "nut",
    n_good: int = 170,
    defects: dict[str, int] | None = None,
    per_placement: int = 1,
    log: bool = True,
) -> Path:
    """A part directory as ``gutteil capture`` leaves it (files plus save events)."""
    part_dir = root / part
    good = part_dir / "raw" / "good"
    good.mkdir(parents=True)
    events: list[dict[str, Any]] = [{"event": "session_start", "session_id": "s1"}]
    seed = 0
    for i in range(n_good):
        p = good / f"g{i:04d}.png"
        data = png(p, seed := seed + 1)
        events.append(
            {
                "event": "save",
                "session_id": "s1",
                "path": p.relative_to(part_dir).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "placement_id": i // per_placement,
            }
        )
    for dtype, n in (defects if defects is not None else {"dent": 30, "scratch": 25}).items():
        d = part_dir / "raw" / "defect" / dtype
        d.mkdir(parents=True)
        for i in range(n):
            p = d / f"d{i:04d}.png"
            data = png(p, seed := seed + 1)
            events.append(
                {
                    "event": "save",
                    "session_id": "s1",
                    "path": p.relative_to(part_dir).as_posix(),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "placement_id": 10_000 + seed,
                }
            )
    if log:
        lines = "\n".join(json.dumps(e) for e in events) + "\n"
        (part_dir / "capture_log.jsonl").write_text(lines)
    return part_dir


def test_policy_numbers() -> None:
    assert required_calibration(0.01) == 100
    assert required_calibration(0.05) == 20
    assert recommended_good(0.01) == 350
    assert recommended_good(0.05) == 300
    assert capture_targets() == (350, 50)


def test_split_for_one_percent(tmp_path: Path) -> None:
    part = make_part(tmp_path, n_good=170)
    payload = own_split(part, alpha=0.01, seed=0, command="test")
    c = payload["counts"]
    assert (c["test_good"], c["calibration"], c["fit"]) == (50, 100, 20)
    assert c["test_defect"] == 55
    assert c["defect_types"] == {"dent": 30, "scratch": 25}
    assert payload["certified_alphas"] == [0.01, 0.05]
    assert any("fit: 20" in w for w in payload["warnings"])
    assert any("calibration-conditional" in n for n in payload["notes"])
    written = json.loads((part / "splits" / "seed0.json").read_text())
    assert written["fingerprint"] == payload["fingerprint"]
    paths = [r["path"] for s in written["splits"].values() for r in s]
    assert len(paths) == len(set(paths)) == 225
    assert {r["label"] for r in written["splits"]["test"]} == {0, 1}
    assert all(r["label"] == 0 for r in written["splits"]["calibration"])
    lines = summary_lines(payload)
    assert "fit 20 | calibration 100 | test 50 good + 55 defective" in lines[1]
    assert "1%, 5%" in lines[2]


def test_split_is_seeded_and_deterministic(tmp_path: Path) -> None:
    part = make_part(tmp_path, n_good=180)
    a = own_split(part, seed=0, out=tmp_path / "a.json")
    b = own_split(part, seed=0, out=tmp_path / "b.json")
    c = own_split(part, seed=1, out=tmp_path / "c.json")
    assert a["splits"] == b["splits"]
    assert a["splits"]["calibration"] != c["splits"]["calibration"]
    assert a["fingerprint"] == c["fingerprint"]


def test_placements_never_straddle_splits(tmp_path: Path) -> None:
    part = make_part(tmp_path, n_good=200, per_placement=4)
    payload = own_split(part, seed=3)
    owner: dict[str, str] = {}
    for name in ("fit", "calibration", "test"):
        for row in payload["splits"][name]:
            if row["label"] == 0:
                assert owner.setdefault(row["placement"], name) == name
    assert payload["counts"]["placements_good"] == 50
    assert payload["counts"]["calibration"] >= 100


def test_five_percent_needs_twenty(tmp_path: Path) -> None:
    part = make_part(tmp_path, n_good=60, defects={"crack": 5})
    with pytest.raises(DataContractError, match="needs 100 good calibration images"):
        own_split(part, alpha=0.01, test_good=20)
    payload = own_split(part, alpha=0.05, test_good=20)
    assert payload["counts"]["calibration"] == 20
    assert payload["certified_alphas"] == [0.05]
    assert any("defective images" in w for w in payload["warnings"])
    with pytest.raises(DataContractError, match="left to fit"):
        own_split(part, alpha=0.05, test_good=31)
    with pytest.raises(ValueError, match="test_good"):
        own_split(part, alpha=0.05, test_good=-1)


def test_contract_layout_errors(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match="no raw/"):
        scan_part(tmp_path / "nothing")
    empty = tmp_path / "empty"
    (empty / "raw" / "good").mkdir(parents=True)
    (empty / "raw" / ".DS_Store").write_text("finder")
    with pytest.raises(DataContractError, match="no images"):
        scan_part(empty)
    for stray in ("raw/notes.txt", "raw/good/a.jpg", "raw/defect/Bad Type", "raw/defect/x.png"):
        part = make_part(tmp_path / stray.replace("/", "_"), n_good=2, defects={})
        target = part / stray
        if stray.endswith("Type"):
            target.mkdir(parents=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("x")
        with pytest.raises(DataContractError, match="unexpected entries"):
            scan_part(part)


def test_contract_image_errors(tmp_path: Path) -> None:
    part = make_part(tmp_path / "a", n_good=3, defects={})
    (part / "raw" / "good" / "zz.png").write_bytes(b"not a png")
    with pytest.raises(DataContractError, match="not a readable PNG"):
        scan_part(part)

    part = make_part(tmp_path / "b", n_good=3, defects={})
    Image.new("RGB", (24, 16)).save(part / "raw" / "good" / "zz.png", format="JPEG")
    with pytest.raises(DataContractError, match="JPEG data"):
        scan_part(part)

    part = make_part(tmp_path / "c", n_good=3, defects={})
    png(part / "raw" / "good" / "zz.png", 99, mode="L")
    with pytest.raises(DataContractError, match="mode L"):
        scan_part(part)

    part = make_part(tmp_path / "d", n_good=3, defects={})
    png(part / "raw" / "good" / "zz.png", 99, size=(32, 16))
    with pytest.raises(DataContractError, match="one size"):
        scan_part(part)

    part = make_part(tmp_path / "e", n_good=3, defects={})
    data = (part / "raw" / "good" / "g0000.png").read_bytes()
    (part / "raw" / "good" / "zz.png").write_bytes(data)
    with pytest.raises(DataContractError, match="same bytes"):
        scan_part(part)


def test_contract_log_checks(tmp_path: Path) -> None:
    part = make_part(tmp_path / "a", n_good=3, defects={})
    png(part / "raw" / "good" / "g0001.png", 12345)  # changed after capture
    with pytest.raises(ChecksumMismatchError):
        scan_part(part)

    part = make_part(tmp_path / "b", n_good=4, defects={})
    png(part / "raw" / "good" / "extra.png", 777)  # copied in by hand
    (part / "raw" / "good" / "g0000.png").unlink()  # deleted by hand
    scan = scan_part(part)
    assert len(scan.images) == 4
    assert any("not in capture_log" in w for w in scan.warnings)
    assert any("missing on disk" in w for w in scan.warnings)
    extra = next(i for i in scan.images if i.path.endswith("extra.png"))
    assert extra.placement == extra.path

    part = make_part(tmp_path / "c", n_good=2, defects={}, log=False)
    assert all(i.placement == i.path for i in scan_part(part).images)

    log = tmp_path / "log.jsonl"
    log.write_text(
        '{"event": "save", "path": "raw/good/a.png", "sha256": "1"}\n\n'
        '{"event": "undo", "path": "raw/good/a.png"}\n'
        '{"event": "save", "path": "raw/good/b.png", "sha256": "2"}\n'
    )
    assert list(read_capture_log(log)) == ["raw/good/b.png"]
    log.write_text("{broken\n")
    with pytest.raises(DataContractError, match="not valid JSON"):
        read_capture_log(log)


def test_fingerprint_depends_on_content(tmp_path: Path) -> None:
    part = make_part(tmp_path, n_good=3, defects={})
    fp1 = data_fingerprint(scan_part(part).images)
    png(part / "raw" / "good" / "g0002.png", 4242)
    (part / "capture_log.jsonl").unlink()
    fp2 = data_fingerprint(scan_part(part).images)
    assert fp1["n_files"] == fp2["n_files"] == 3
    assert fp1["sha256"] != fp2["sha256"]
    assert len(fp1["combined"]) == 16


def test_invalid_part_name(tmp_path: Path) -> None:
    bad = tmp_path / "Bad Part"
    bad.mkdir()
    with pytest.raises(DataContractError, match="part name"):
        own_split(bad)


def test_cli_own_split(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_part(tmp_path, part="bolt", n_good=170)
    assert cli.main(["own-split", "--part", "bolt", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "fit 20 | calibration 100" in out
    assert "warning: fit: 20 good images" in out
    assert cli.main(["own-split", "--part", "missing", "--root", str(tmp_path)]) == 1
    assert "own-split failed" in capsys.readouterr().out
