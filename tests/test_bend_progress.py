import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from bend_progress import classify_pair, measure
from first_cast_noise import score
from longitudinal_noise import contrasts


def test_window_excludes_preexisting_wave_and_includes_last_tick():
    x = np.zeros((1300, 46))
    x[:, 1:39:3] = np.arange(len(x))[:, None]*1e-6
    for i in range(5):
        x[99+300*i, 43-i] = 1
    r = measure(x, 99, 1201, -1)
    assert r["waves"] == 1 and r["first_ms"] == 1
    assert r["during"] == pytest.approx(-1201)
    assert measure(x, 100, 1200, 1)["waves"] == 0
    assert measure(x, 99, 1200, 1)["waves"] == 0
    assert classify_pair(0, 0) == "absent"
    assert classify_pair(-1, 1) == "opposite"


def test_direction_repeats_exclude_original_and_reversed_matches():
    x = np.tile([[5, 1], [6, 2]], (6, 1, 1))
    x[3:] = x[3:, ::-1]
    assert not score(x, 0)["robust"]
    x[3] = x[0]
    assert score(x, 0)["robust"]


def test_first_event_included_but_later_feedback_censored():
    t = np.full((3, 2, 6), -1)
    t[0, 1, 0] = 10
    t[1, 1, 1] = 11
    r = contrasts(t, 0)
    assert r["limit"] == 11 and r["actual"] == [19990, 19990]
    np.testing.assert_allclose(r["early"], [1/6, 1/6])
    assert contrasts(np.full_like(t, -1), 0)["early"] == [0, 0]
