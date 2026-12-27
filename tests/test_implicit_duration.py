from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_implicit_duration import summarize


def test_use_total_elapsed_not_mean_of_rates():
    elapsed = np.repeat([.5, 1.5], 60)
    report = summarize(elapsed)
    assert report["wall_s"] == 120 and report["realtime"] == 1
    assert report["realtime_windows"] == 6
    assert report["windows_10s_wall_s"] == [5]*6 + [15]*6
    with pytest.raises(ValueError):
        summarize(elapsed[:-1])
    elapsed[3] = np.nan
    with pytest.raises(ValueError):
        summarize(elapsed)
