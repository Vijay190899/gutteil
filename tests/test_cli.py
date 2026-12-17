from __future__ import annotations

import hashlib
import shutil
import tarfile
from pathlib import Path

import pytest

from gutteil import cli
from gutteil.data import download as dl
from tests.conftest import make_synthetic_visa


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def packed_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """A synthetic dataset packed like the real archive, plus its split CSV."""
    src = make_synthetic_visa(tmp_path / "src", n_train=12, n_test_good=2, n_test_bad=2)
    archive = tmp_path / "VisA.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(src.root / "candle", arcname="candle")
    csv_copy = tmp_path / "1cls.csv"
    shutil.copy(src.csv, csv_copy)
    return archive, csv_copy


def test_data_command_downloads_verifies_and_extracts(
    packed_dataset: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, csv_path = packed_dataset
    monkeypatch.setattr(dl, "VISA_ARCHIVE_URL", archive.resolve().as_uri())
    monkeypatch.setattr(dl, "VISA_ARCHIVE_SHA256", _sha(archive))
    monkeypatch.setattr(dl, "SPLIT_CSV_URL", csv_path.resolve().as_uri())
    monkeypatch.setattr(dl, "SPLIT_CSV_SHA256", _sha(csv_path))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert cli.main(["data"]) == 0
    assert (work / "data" / "visa" / "candle").is_dir()
    fp = dl.read_fingerprint(work / "data" / "fingerprint.json")
    assert fp.archive_sha256 == _sha(archive)
    # Second call: everything cached, still validates.
    assert cli.main(["data", "--skip-hash-check"]) == 0


def test_data_command_reports_missing_files(
    packed_dataset: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, csv_path = packed_dataset
    monkeypatch.setattr(dl, "VISA_ARCHIVE_URL", archive.resolve().as_uri())
    monkeypatch.setattr(dl, "VISA_ARCHIVE_SHA256", _sha(archive))
    monkeypatch.setattr(dl, "SPLIT_CSV_URL", csv_path.resolve().as_uri())
    monkeypatch.setattr(dl, "SPLIT_CSV_SHA256", _sha(csv_path))
    work = tmp_path / "work2"
    work.mkdir()
    monkeypatch.chdir(work)
    assert cli.main(["data", "--skip-hash-check"]) == 0
    next((work / "data" / "visa" / "candle" / "Data" / "Images" / "Normal").iterdir()).unlink()
    assert cli.main(["data", "--skip-hash-check"]) == 1


def test_parser_defaults() -> None:
    args = cli.build_parser().parse_args(["exp001"])
    assert args.seeds == [0, 1, 2]
    assert args.coreset_ratio == 0.1
    args = cli.build_parser().parse_args(["exp002", "--categories", "pcb1"])
    assert args.categories == ["pcb1"]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])
