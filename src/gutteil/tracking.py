"""Run metadata, results JSON and MLflow tracking.

Every result file records the git commit, the dataset fingerprint, seeds, hardware, wall
time and the exact command, so a number in the README can be traced to the run that made it.
MLflow (SQLite backend, ``sqlite:///mlflow.db``, git-ignored) holds the same numbers for
browsing; the committed JSON is the record that survives without the database.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from gutteil.logs import get_logger

log = get_logger(__name__)

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def git_sha(repo: Path | None = None) -> str:
    """Current commit, with ``-dirty`` appended when tracked files have uncommitted changes."""
    cwd = str(repo) if repo else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def hardware_info() -> dict[str, Any]:
    """Describe the machine a run executed on."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
    }
    try:  # pragma: no cover - macOS only
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\n")
        info["cpu_brand"] = out[0].strip()
        info["memory_gb"] = round(int(out[1]) / 2**30, 1)
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        pass
    return info


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MiB."""
    import resource  # noqa: PLC0415  # POSIX only

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def run_metadata(
    *,
    experiment: str,
    command: str,
    seeds: list[int],
    data_fingerprint: Mapping[str, str] | None,
    wall_time_s: float,
    extra: Mapping[str, Any] | None = None,
    code_version: str | None = None,
) -> dict[str, Any]:
    """The provenance block stored at the top of every results file.

    ``code_version`` should be the commit captured when the run *started*; reading it at the
    end would pick up commits made while a long run was going.
    """
    meta: dict[str, Any] = {
        "experiment": experiment,
        "created_utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "git_sha": code_version or git_sha(),
        "command": command,
        "seeds": seeds,
        "data_fingerprint": dict(data_fingerprint) if data_fingerprint else None,
        "hardware": hardware_info(),
        "wall_time_s": round(wall_time_s, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    if extra:
        meta.update(extra)
    return meta


def derived_meta(
    *, source_meta: Mapping[str, Any], inputs: Mapping[str, Path], command: str
) -> dict[str, Any]:
    """Provenance for a results file derived from another one (no model, no data access).

    The experiment's own commit and data fingerprint are carried over, so a derived number
    points at the run that produced it; the inputs are pinned by SHA-256.
    """
    from gutteil.data.contracts import file_sha256  # noqa: PLC0415  # avoid an import cycle

    return {
        "experiment": source_meta.get("experiment"),
        "git_sha": source_meta.get("git_sha"),
        "data_fingerprint": source_meta.get("data_fingerprint"),
        "seeds": source_meta.get("seeds"),
        "derived_by": {
            "command": command,
            "script_git_sha": git_sha(),
            "inputs": {name: file_sha256(path) for name, path in inputs.items()},
        },
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write pretty, key-sorted JSON so diffs of result files stay readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Tracker:
    """Thin wrapper over MLflow so pipelines can run with tracking switched off."""

    def __init__(self, experiment: str, uri: str = DEFAULT_TRACKING_URI, enabled: bool = True):
        self.experiment = experiment
        self.uri = uri
        self.enabled = enabled
        if enabled:
            import mlflow  # noqa: PLC0415  # heavy import, only when tracking is on

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)

    @contextmanager
    def run(
        self,
        name: str,
        params: Mapping[str, Any],
        tags: Mapping[str, str],
    ) -> Iterator[RunHandle]:
        """Open a run; yields a handle for logging metrics. Without MLflow the id is ``None``."""
        if not self.enabled:
            yield RunHandle(None)
            return
        import mlflow  # noqa: PLC0415

        with mlflow.start_run(run_name=name, tags=dict(tags)) as active:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            yield RunHandle(active.info.run_id)


class RunHandle:
    """Logs metrics and artefacts to the active MLflow run (no-op when tracking is off)."""

    def __init__(self, run_id: str | None) -> None:
        self.run_id = run_id

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log scalar metrics; NaN values are skipped."""
        if self.run_id is None:
            return
        import mlflow  # noqa: PLC0415

        clean = {k: float(v) for k, v in metrics.items() if not math.isnan(float(v))}
        mlflow.log_metrics(clean)

    def log_artifact(self, path: Path) -> None:
        """Attach a file to the run."""
        if self.run_id is None:
            return
        import mlflow  # noqa: PLC0415

        mlflow.log_artifact(str(path))
