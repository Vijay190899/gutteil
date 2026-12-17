from __future__ import annotations

import csv
import hashlib
import io
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

from gutteil.data import download as dl
from gutteil.data.contracts import (
    check_catalogue,
    check_content_disjoint,
    check_disjoint,
    check_image_array,
    check_mask_array,
    check_sample_arrays,
)
from gutteil.data.splits import calibration_size, make_split
from gutteil.data.visa import Sample, load_image, load_mask, read_split_csv, select
from gutteil.errors import (
    ChecksumMismatchError,
    DataContractError,
    LeakageError,
    UpstreamUnavailableError,
)
from tests.conftest import SyntheticVisa


def _write_csv(path: Path, rows: list[list[str]], header: list[str] | None = None) -> Path:
    with path.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(header or ["object", "split", "label", "image", "mask"])
        w.writerows(rows)
    return path


def test_read_split_csv(synthetic_visa: SyntheticVisa) -> None:
    samples = read_split_csv(synthetic_visa.csv)
    assert len(samples) == 140
    check_catalogue(samples)
    bad = select(samples, "candle", split="test", label=1)
    assert len(bad) == 10
    assert all(s.mask is not None for s in bad)
    assert samples[0].key == samples[0].image


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (["candle", "val", "normal", "candle/Data/Images/Normal/1.JPG", ""], "unknown split"),
        (["candle", "train", "good", "candle/Data/Images/Normal/1.JPG", ""], "unknown label"),
        (["teapot", "train", "normal", "teapot/Data/Images/Normal/1.JPG", ""], "unknown object"),
    ],
)
def test_read_split_csv_rejects_bad_rows(tmp_path: Path, row: list[str], message: str) -> None:
    with pytest.raises(DataContractError, match=message):
        read_split_csv(_write_csv(tmp_path / "x.csv", [row]))


def test_read_split_csv_rejects_bad_header(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match="columns"):
        read_split_csv(_write_csv(tmp_path / "x.csv", [], header=["a", "b"]))


def _s(split: str, label: int, image: str, mask: str | None = None) -> Sample:
    return Sample("candle", split, label, image, mask)  # type: ignore[arg-type]


GOOD = [
    _s("train", 0, "candle/Data/Images/Normal/1.JPG"),
    _s("test", 0, "candle/Data/Images/Normal/2.JPG"),
    _s("test", 1, "candle/Data/Images/Anomaly/1.JPG", "candle/Data/Masks/Anomaly/1.png"),
]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([GOOD[0]], "listed twice"),
        ([_s("test", 1, "candle/Data/Images/Anomaly/9.JPG")], "without a mask"),
        ([_s("test", 1, "candle/Data/Images/Normal/9.JPG", "m.png")], "not in Anomaly"),
        ([_s("test", 0, "candle/Data/Images/Normal/9.JPG", "m.png")], "good image with a mask"),
        ([_s("test", 0, "candle/Data/Images/Anomaly/9.JPG")], "not in Normal"),
        ([_s("train", 1, "candle/Data/Images/Anomaly/9.JPG", "m.png")], "1-class train"),
        ([Sample("pcb1", "train", 0, "candle/x/Normal/1.JPG", None)], "does not belong"),
    ],
)
def test_check_catalogue_violations(extra: list[Sample], message: str) -> None:
    with pytest.raises(DataContractError, match=message):
        check_catalogue([*GOOD, *extra])


def test_check_catalogue_needs_all_parts() -> None:
    with pytest.raises(DataContractError, match="empty"):
        check_catalogue([])
    with pytest.raises(DataContractError, match="no samples"):
        check_catalogue(GOOD[:2])


def test_image_and_mask_contracts() -> None:
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=bool)
    check_sample_arrays(img, mask, 0, 8)
    with pytest.raises(DataContractError, match="image has shape"):
        check_image_array(np.zeros((8, 8), dtype=np.uint8), 8)
    with pytest.raises(DataContractError, match="mask has shape"):
        check_mask_array(np.zeros((8, 9), dtype=bool), 0, 8)
    with pytest.raises(DataContractError, match="empty mask"):
        check_mask_array(mask, 1, 8)
    mask[0, 0] = True
    with pytest.raises(DataContractError, match="good image has defect"):
        check_mask_array(mask, 0, 8)


def test_load_image_and_mask(synthetic_visa: SyntheticVisa) -> None:
    samples = read_split_csv(synthetic_visa.csv)
    bad = select(samples, "candle", "test", 1)[0]
    img = load_image(synthetic_visa.root, bad, 32)
    mask = load_mask(synthetic_visa.root, bad, 32)
    check_sample_arrays(img, mask, 1, 32)
    good = select(samples, "candle", "test", 0)[0]
    assert not load_mask(synthetic_visa.root, good, 32).any()


def test_split_is_seeded_disjoint_and_order_free(synthetic_visa: SyntheticVisa) -> None:
    samples = read_split_csv(synthetic_visa.csv)
    a = make_split(samples, "candle", seed=0, cal_fraction=0.2, min_cal=20)
    b = make_split(list(reversed(samples)), "candle", seed=0, cal_fraction=0.2, min_cal=20)
    c = make_split(samples, "candle", seed=1, cal_fraction=0.2, min_cal=20)
    assert a.calibration == b.calibration
    assert a.calibration != c.calibration
    assert len(a.calibration) == 24
    assert len(a.fit) == 96
    assert len(a.test) == 20
    a.assert_disjoint()
    keys = {s.key for s in a.fit} | {s.key for s in a.calibration}
    assert keys == {s.key for s in select(samples, "candle", "train")}


def test_calibration_floor() -> None:
    assert calibration_size(450, 0.2, 100) == 100
    assert calibration_size(900, 0.2, 100) == 180
    with pytest.raises(DataContractError, match="still leave"):
        calibration_size(100, 0.2, 100)
    with pytest.raises(ValueError, match="cal_fraction"):
        calibration_size(100, 1.2, 10)


def test_split_requires_samples(synthetic_visa: SyntheticVisa) -> None:
    samples = read_split_csv(synthetic_visa.csv)
    with pytest.raises(DataContractError, match="missing"):
        make_split(samples, "pcb1", seed=0)


def test_leakage_checks(synthetic_visa: SyntheticVisa, tmp_path: Path) -> None:
    with pytest.raises(LeakageError, match="both"):
        check_disjoint({"fit": ["a", "b"], "calibration": ["b"]})
    check_disjoint({"fit": ["a"], "calibration": ["b"]})
    root = tmp_path / "imgs"
    root.mkdir()
    (root / "a.png").write_bytes(b"same")
    (root / "b.png").write_bytes(b"same")
    (root / "c.png").write_bytes(b"other")
    assert check_content_disjoint(root, {"train": ["a.png"], "test": ["c.png"]}) == 2
    with pytest.raises(LeakageError, match="same bytes"):
        check_content_disjoint(root, {"train": ["a.png"], "test": ["b.png"]})


def test_download_verify_extract_and_fingerprint(tmp_path: Path) -> None:
    src = tmp_path / "src.txt"
    src.write_bytes(b"hello")
    dest = tmp_path / "out" / "copy.txt"
    dl.download(src.resolve().as_uri(), dest)
    assert dest.read_bytes() == b"hello"
    dl.download("file:///does/not/matter", dest)  # existing file: skipped
    digest = hashlib.sha256(b"hello").hexdigest()
    assert dl.verify_sha256(dest, digest) == digest
    with pytest.raises(ChecksumMismatchError):
        dl.verify_sha256(dest, "0" * 64)
    with pytest.raises(UpstreamUnavailableError):
        dl.download((tmp_path / "missing.bin").resolve().as_uri(), tmp_path / "x.bin")

    archive = tmp_path / "a.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(src, arcname="cat/file.txt")
    assert dl.safe_extract(archive, tmp_path / "x") == 1
    assert (tmp_path / "x" / "cat" / "file.txt").exists()

    fp = dl.DataFingerprint("a" * 64, "b" * 64)
    dl.write_fingerprint(fp, tmp_path / "fp.json")
    again = dl.read_fingerprint(tmp_path / "fp.json")
    assert again == fp
    assert len(fp.short) == 16
    assert fp.to_dict()["combined"] == fp.short


def test_safe_extract_refuses_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("../escape.txt")
        payload = b"x"
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    with pytest.raises(tarfile.TarError):
        dl.safe_extract(archive, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()
    shutil.rmtree(tmp_path / "dest", ignore_errors=True)
