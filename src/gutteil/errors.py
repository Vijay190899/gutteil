"""Error taxonomy.

Every failure the pipeline can meet at a boundary has its own exception type and a stable
``code`` that appears in structured logs, so a failed run can be grouped by cause without
parsing messages.
"""

from __future__ import annotations


class GutteilError(Exception):
    """Base class for all errors raised deliberately by this package."""

    code = "gutteil_error"


class DataContractError(GutteilError):
    """Input data broke a documented contract (shape, label, split, schema)."""

    code = "data_contract_violation"


class ChecksumMismatchError(GutteilError):
    """A downloaded or cached artefact does not match its recorded SHA-256."""

    code = "checksum_mismatch"


class UpstreamUnavailableError(GutteilError):
    """A remote source (dataset host, weight server) could not be reached."""

    code = "upstream_unavailable"


class InsufficientCalibrationError(GutteilError):
    """Too few calibration scores to give the requested guarantee."""

    code = "insufficient_calibration_data"


class LeakageError(DataContractError):
    """The same image appears in two splits that must be disjoint."""

    code = "leakage_detected"


class ExportMismatchError(GutteilError):
    """An exported model disagrees with the reference implementation beyond tolerance."""

    code = "export_mismatch"
