"""Field boundaries and adaptive input-rate ceiling are distinct."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_odor_exposure import measure  # noqa: E402


def test_field_boundaries_and_rate_ceiling():
    c = np.array([[0., 1.], [1., 1.], [1., .1], [.4, .6], [0., 0.]])
    out = measure(c, np.array([[0., 0.], [.4, 0.], [.1, -.1], [.5, .4], [-.5, -.4]]))
    assert out["field_ms"] == [1, 1, 3]
    assert out["both_low_high_opposite_ms"] == [1, 1, 1]
    assert out["rate_ms"] == [3, 1, 1]
    assert out["low_ms"] == [2, 1]
    assert out["high_ms"] == [2, 2]
    np.testing.assert_allclose(out["dose_s"], [.0024, .0027])
