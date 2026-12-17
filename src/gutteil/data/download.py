"""Fetch VisA and its split CSV, verify SHA-256 fingerprints, extract safely.

The archive is untrusted input: it is extracted with tarfile's ``data`` filter, which
refuses absolute paths, parent-directory escapes, links outside the target and device files.
Nothing from the archive is ever executed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from gutteil.data.contracts import file_sha256
from gutteil.errors import ChecksumMismatchError, UpstreamUnavailableError
from gutteil.logs import get_logger

log = get_logger(__name__)

VISA_ARCHIVE_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
SPLIT_CSV_COMMIT = "6dbf63c1f0ac62140e506753e68b4fecb437a5ff"
SPLIT_CSV_URL = (
    "https://raw.githubusercontent.com/amazon-science/spot-diff/"
    f"{SPLIT_CSV_COMMIT}/split_csv/1cls.csv"
)
# Fingerprints recorded on first download (docs/DATA_CARD.md). A mismatch stops the pipeline.
VISA_ARCHIVE_SHA256 = "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
SPLIT_CSV_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"


@dataclass(frozen=True, slots=True)
class DataFingerprint:
    """Identifies the exact dataset version a result was computed on."""

    archive_sha256: str
    split_csv_sha256: str

    @property
    def short(self) -> str:
        """A combined 16-hex-digit tag for run metadata."""
        combined = f"{self.archive_sha256}:{self.split_csv_sha256}".encode()
        return hashlib.sha256(combined).hexdigest()[:16]

    def to_dict(self) -> dict[str, str]:
        """Serialisable form including the combined tag."""
        return {**asdict(self), "combined": self.short}


def download(url: str, dest: Path, timeout: float = 60.0) -> Path:
    """Stream ``url`` to ``dest`` via a ``.part`` file; skip if ``dest`` already exists."""
    if dest.exists():
        log.info("download_skipped", extra={"path": str(dest)})
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise UpstreamUnavailableError(f"could not fetch {url}: {exc}") from exc
    part.rename(dest)
    log.info("download_done", extra={"path": str(dest), "bytes": dest.stat().st_size})
    return dest


def verify_sha256(path: Path, expected: str) -> str:
    """Return the file's SHA-256, raising ``ChecksumMismatchError`` if it differs from ``expected``."""
    actual = file_sha256(path)
    if actual != expected:
        raise ChecksumMismatchError(f"{path.name}: sha256 {actual} != expected {expected}")
    return actual


def safe_extract(archive: Path, dest: Path) -> int:
    """Extract a tar archive with the ``data`` filter; returns the number of members."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        tar.extractall(dest, filter="data")
    log.info("extract_done", extra={"archive": archive.name, "members": len(members)})
    return len(members)


def write_fingerprint(fp: DataFingerprint, path: Path) -> None:
    """Persist the dataset fingerprint next to the data for later runs to pick up."""
    path.write_text(json.dumps(fp.to_dict(), indent=2) + "\n", encoding="utf-8")


def read_fingerprint(path: Path) -> DataFingerprint:
    """Load a fingerprint written by ``write_fingerprint``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DataFingerprint(raw["archive_sha256"], raw["split_csv_sha256"])
