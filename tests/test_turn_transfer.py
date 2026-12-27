import sys
from pathlib import Path

import pytest
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_turn_transfer import arc_point, decompose


def test_arc_length_point_uses_length_not_index():
    xy = np.array([[[0., 0.], [1., 0.], [1., 3.]]])
    np.testing.assert_allclose(arc_point(xy, .5), [[1., 1.]])


def test_follow_vs_unwind_and_wrap():
    assert decompose(170, -130, -132, -135) == (55, 2, 3)
    assert decompose(170, -130, 170, 170) == (0, 60, 0)
    assert decompose(-170, 130, -170, -170) == (0, 60, 0)
