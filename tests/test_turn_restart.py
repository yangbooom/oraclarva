import sys
from pathlib import Path

import pytest
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_turn_restart import classify, first_crossings, pivot


def test_crossings_respect_lookback_and_cutoff():
    z = np.full((150, 3), 100.)
    z[30:, 0] = 94
    z[:, 1] = 100 - .06*np.arange(len(z))
    z[149:, 2] = 95
    assert first_crossings(z, .05) == [30, None, 149]


def test_order_and_ties():
    assert classify(10, 20) == "tie"
    assert classify(10, 21) == "bend_first"
    assert classify(None, 1) == "tail_only"
    assert classify(8, None) == "bend_only"
    assert classify(12, 1) == "tail_first"
    assert classify(None, None) == "neither"


def test_pivot_mirrored():
    xy = np.array([[0., 0.], [1., 0.], [2., 0.], [2., 1.]])
    assert pivot(xy, -1) == 2
    assert pivot(xy*[1, -1], 1) == 2
