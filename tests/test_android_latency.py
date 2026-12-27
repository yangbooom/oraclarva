from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from check_android_latency import summarize


def test_jni_budget_and_last_partial_frame():
    ticks = [1]+[10]*3799+[9]
    row = dict(adaptive=True, ticks=ticks, latency_ns=[i*1_000_000 for i in ticks])
    result = summarize(row)
    assert result["jni_s"] == 38
    assert result["calls"] == 3801 and result["over_10ms"] == 0
    with pytest.raises(ValueError):
        summarize(row | {"adaptive": False})
    ticks[1], ticks[2] = 11, 9
    with pytest.raises(ValueError):
        summarize(row)
