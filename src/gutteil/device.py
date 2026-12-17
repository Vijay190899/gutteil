"""Pick the compute device: Apple MPS when it is usable, otherwise CPU."""

from __future__ import annotations

import torch

from gutteil.logs import get_logger

log = get_logger(__name__)


def select_device(preference: str = "auto") -> torch.device:
    """Return ``mps`` if requested (or ``auto``) and it passes a smoke test, else ``cpu``."""
    if preference == "cpu":
        return torch.device("cpu")
    if preference in ("auto", "mps") and torch.backends.mps.is_available():
        try:
            probe = torch.ones(4, device="mps")
            if float((probe * 2).sum().cpu()) == 8.0:
                return torch.device("mps")
        except RuntimeError as exc:  # pragma: no cover - depends on the machine
            log.warning("mps_unusable", extra={"error": str(exc)})
    if preference == "mps":
        log.warning("mps_requested_but_unavailable")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Block until queued work on ``device`` has finished (for honest timings)."""
    if device.type == "mps":  # pragma: no cover - depends on the machine
        torch.mps.synchronize()
