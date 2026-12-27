import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from relay_panel import panel
from relay_threshold import integrate
from relay_phase import reconstruct


def test_exact_decay_and_first_crossing():
    np.testing.assert_allclose(integrate(np.zeros((5, 5)), 10, "exact"),
                               10 * np.exp(-.05 * np.arange(1, 6)))
    for method in ("current", "semi", "exact"):
        assert len(integrate([[4., 0.], [1., 0.]], 0, method)) == 1


def test_silent_clock_and_single_arrival():
    y = np.zeros((700, 44), dtype=np.uint8)
    assert panel(y) == {"complete": 0, "failures": []}
    y[0, 9] = 1
    assert np.flatnonzero(reconstruct(y, False) >= 15)[0] == 572
    y[560, 43] = 1
    case, = panel(y)["failures"]
    assert case["peak_mv"] < 15 < case["without_sez_peak"]
    y[0, 25] = 1
    with pytest.raises(ValueError, match="silent"):
        panel(y)
