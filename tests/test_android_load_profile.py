from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from profile_android_load import summarize


def test_load_windows_and_no_stepping():
    rows = np.zeros((201, 62), dtype=np.int64)
    rows[:, :2] = [2_000_000, 40_000]
    rows[0, 0] = 7_000_000
    stats = rows[:, 2:].reshape(201, 3, 20)
    stats[:, :, 3:5] = 100
    stats[:, 1, :2] = [20, 2000]
    stats[:, 2, 3] = np.arange(201) + 10
    result = summarize(rows)
    assert result["first_load_ms"] == 7
    assert result["warm_load_p50_p95_ms"] == [2, 2]
    assert result["warm_requested_calls_bytes_median"] == [20, 2000]
    assert result["release_rss_first_last_five_warm_medians_bytes"] == [13, 208]
    stats[1, 1, 15] = 1
    with pytest.raises(ValueError, match="simulation activity"):
        summarize(rows)
