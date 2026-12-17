"""The decision layer: the model proposes a score, explicit code decides.

A ``Verdict`` records everything needed to trace a judgement afterwards: which part, which
score, which threshold (and the guarantee it was calibrated for) and which model version.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from gutteil.calibration import ConformalThreshold


class Outcome(StrEnum):
    """Accept (good part) or reject (scrap / rework)."""

    GUTTEIL = "gutteil"
    AUSSCHUSS = "ausschuss"


@dataclass(frozen=True, slots=True)
class Verdict:
    """One traceable decision about one part."""

    part_id: str
    score: float
    threshold: float
    alpha: float
    outcome: Outcome
    model_version: str
    calibration_n: int

    def to_dict(self) -> dict[str, Any]:
        """Serialisable form (e.g. for an OPC UA or MQTT payload)."""
        return {
            "part_id": self.part_id,
            "score": self.score,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "outcome": self.outcome.value,
            "model_version": self.model_version,
            "calibration_n": self.calibration_n,
        }


def decide(
    part_id: str, score: float, threshold: ConformalThreshold, model_version: str
) -> Verdict:
    """Reject the part if its score is strictly above the calibrated threshold."""
    if math.isnan(score):  # NaN never passes silently
        raise ValueError(f"part {part_id}: score is NaN")
    outcome = Outcome.AUSSCHUSS if score > threshold.threshold else Outcome.GUTTEIL
    return Verdict(
        part_id=part_id,
        score=float(score),
        threshold=threshold.threshold,
        alpha=threshold.alpha,
        outcome=outcome,
        model_version=model_version,
        calibration_n=threshold.n_calibration,
    )
