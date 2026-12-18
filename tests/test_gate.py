from __future__ import annotations

import numpy as np
import pytest

from gutteil.gate import gate_category, tail_p_value


def _draw(rng: np.random.Generator, n: int, shift: float = 0.0) -> np.ndarray:
    return rng.normal(0.0, 1.0, n) + shift


def test_tail_p_value_basics() -> None:
    assert tail_p_value(0, 100, 181, 181) == 1.0
    small = tail_p_value(7, 100, 181, 181)
    assert 0 < small < 0.01  # pcb1's seed-2 count in EXP-001
    assert tail_p_value(1, 100, 181, 181) > 0.3


def test_exchangeable_category_is_certified() -> None:
    rng = np.random.default_rng(0)
    cal = [_draw(rng, 180) for _ in range(3)]
    good = [_draw(rng, 100) for _ in range(3)]
    v = gate_category("x", cal, good, [0, 1, 2], 0.05)
    assert v.certified
    assert v.reason.startswith("certified")
    assert len(v.seeds) == 3
    assert v.to_dict()["seeds"][0]["n_cal"] == 180


def test_shifted_good_parts_fail_the_gate() -> None:
    rng = np.random.default_rng(1)
    cal = [_draw(rng, 180) for _ in range(3)]
    good = [_draw(rng, 100, shift=1.5) for _ in range(3)]
    v = gate_category("x", cal, good, [0, 1, 2], 0.05)
    assert not v.certified
    assert "score higher" in v.reason


def test_too_few_calibration_images() -> None:
    rng = np.random.default_rng(2)
    v = gate_category("x", [_draw(rng, 90)], [_draw(rng, 50)], [0], 0.01)
    assert not v.certified
    assert "at least 99" in v.reason
    pac = gate_category("x", [_draw(rng, 181)], [_draw(rng, 50)], [0], 0.01, method="pac")
    assert "at least 230" in pac.reason
    assert pac.delta == 0.1
    ok = gate_category("x", [_draw(rng, 300)], [_draw(rng, 50)], [0], 0.05, method="pac")
    assert ok.method == "pac"
    with pytest.raises(ValueError, match="per seed"):
        gate_category("x", [_draw(rng, 10)], [], [0], 0.05)


def test_min_flagged_and_power() -> None:
    from gutteil.gate import flag_probability, min_flagged

    # 100 good test parts against the maximum of 181 calibration parts (alpha = 1 %).
    x = min_flagged(100, 181, 181)
    assert x == 5
    assert tail_p_value(x, 100, 181, 181) < 0.01 <= tail_p_value(x - 1, 100, 181, 181)
    assert flag_probability(0.0, 100, 181, 181) == 0.0
    low, high = flag_probability(0.02, 100, 181, 181), flag_probability(0.03, 100, 181, 181)
    assert 0.0 < low < high < 1.0
    assert min_flagged(1, 1000, 10) is None  # one test part can never be flagged here
    assert flag_probability(0.5, 1, 1000, 10) == 0.0
