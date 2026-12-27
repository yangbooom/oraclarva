import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from profile_mobile_tendons import summarize


def test_paired_tendon_projection_uses_measured_combined_time():
    times = np.tile([32., 3., 2., 4.], (1000, 1))
    times[0, 3] = 34.
    summary = summarize(times)
    assert summary["faster_poses"] == 999
    assert summary["projected_saving_s"] == pytest.approx(2.797)
    assert summary["median_us"] == [32., 3., 2., 4.]
    with pytest.raises(ValueError):
        summarize(times[:-1])
    times[0, 0] = np.nan
    with pytest.raises(ValueError):
        summarize(times)
