import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_android_heap import summarize


def test_heap_reports_live_and_reserved_independently():
    rows = np.tile([100, 2000, 5000, 6000], (201, 3, 1))
    rows[:, 1, :2] += [20, 400]
    rows[-1, 2, :] += [1, 8, 100, 50]
    result = summarize(rows)
    assert result["after_warmup_delta"] == [1, 8, 100, 50]
    assert result["loaded_blocks_bytes_median"] == [20, 400]
    rows[1, 1, :2] = rows[1, 0, :2]
    with pytest.raises(ValueError, match="Positive control"):
        summarize(rows)
