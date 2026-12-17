"""Seeded fit / calibration / test split protocol (see docs/EVAL_PROTOCOL.md).

VisA's official 1-class train split holds only good images. We divide it, per category and
per seed, into a *fit* set (feeds the PatchCore memory bank) and a *calibration* set (sets the
conformal threshold). The official test split is used untouched for evaluation only.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gutteil.data.contracts import check_disjoint
from gutteil.data.visa import Sample, select
from gutteil.errors import DataContractError

DEFAULT_CAL_FRACTION = 0.2
# Split conformal with n calibration scores can certify a false-reject rate alpha only if
# n >= 1/alpha - 1. A floor of 100 keeps alpha = 1 % attainable for every VisA category.
DEFAULT_MIN_CAL = 100


@dataclass(frozen=True, slots=True)
class CategorySplit:
    """The three disjoint image sets used for one category and one seed."""

    category: str
    seed: int
    fit: tuple[Sample, ...]
    calibration: tuple[Sample, ...]
    test: tuple[Sample, ...]

    def assert_disjoint(self) -> None:
        """Re-check the leakage rule: no image in more than one set."""
        check_disjoint(
            {
                "fit": (s.key for s in self.fit),
                "calibration": (s.key for s in self.calibration),
                "test": (s.key for s in self.test),
            }
        )


def _stable_id(name: str) -> int:
    """Process-independent integer for a category name (``hash()`` is salted per process)."""
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def calibration_size(n_train: int, cal_fraction: float, min_cal: int) -> int:
    """Number of good training images held out for calibration."""
    if not 0.0 < cal_fraction < 1.0:
        raise ValueError(f"cal_fraction must be in (0, 1), got {cal_fraction}")
    n_cal = max(math.ceil(cal_fraction * n_train), min_cal)
    if n_cal >= n_train:
        raise DataContractError(
            f"{n_train} good training images cannot provide {n_cal} calibration images "
            "and still leave a fit set"
        )
    return n_cal


def make_split(
    samples: Sequence[Sample],
    category: str,
    seed: int,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    min_cal: int = DEFAULT_MIN_CAL,
) -> CategorySplit:
    """Split one category's official train-good images into fit and calibration sets.

    The order of the CSV does not matter: images are sorted by path before a seeded
    permutation, and the generator is keyed on (seed, category) so categories do not share
    random streams.
    """
    train = sorted(select(samples, category, split="train", label=0), key=lambda s: s.key)
    test = select(samples, category, split="test")
    if not train or not test:
        raise DataContractError(f"{category}: missing train or test samples")
    n_cal = calibration_size(len(train), cal_fraction, min_cal)
    rng = np.random.default_rng([seed, _stable_id(category)])
    order = rng.permutation(len(train))
    calibration = tuple(train[i] for i in sorted(order[:n_cal]))
    fit = tuple(train[i] for i in sorted(order[n_cal:]))
    split = CategorySplit(category, seed, fit, calibration, tuple(test))
    split.assert_disjoint()
    return split
