import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from probe_kc_overlap import overlap, selectivity  # noqa: E402


def test_active_weakening_and_normalization():
    w = np.array([[2., 1.], [4., 0.], [1., 5.]])
    after = np.array([[1., 1.], [4., 0.], [.5, 0.]])
    result = overlap(w, after, np.array([2, 1, 0]))
    assert result["changed"] == 3
    assert result["changed_active"] == 1
    assert result["initial_input"] == 10
    assert result["lost_input"] == 2
    assert result["q"] == .2
    assert overlap(w, after, np.zeros(3))["q"] is None


def test_matching_sign_and_denominator():
    v = {("A+", "A"): .3, ("B+", "A"): .1, ("A+", "B"): .2, ("B+", "B"): .6}
    assert selectivity(v) == pytest.approx(.3)
    v["A+", "A"] = None
    assert selectivity(v) is None
    del v["B+", "B"]
    with pytest.raises(ValueError):
        selectivity(v)
