"""Synthetic counter deltas and parity checks, no simulation."""
from copy import deepcopy
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from profile_android_continuous import summarize, verify_match


def test_steady_state_counters_exclude_loading():
    raw = dict(samples=[[100*i, 1200*i, i, 1000, 2000]+[0]*15 for i in range(40)],
               java=list(range(39)),latency_ns=[1000000]*38000,frames="mesh",
               parity=dict(exact=True,native={}))
    report=summarize(raw)
    assert report["jni_seconds"]==38 and report["cpp_calls"]==3800
    assert report["cpp_calls_per_sim_s"]==100 and report["cpp_bytes_per_jni_s"]==1200
    assert report["intervals"][-1]["second"]==38
    verify_match(raw,raw)
    wrong=deepcopy(raw)
    wrong["samples"][5][2]+=1
    with pytest.raises(ValueError):
        verify_match(raw,wrong)
    with pytest.raises(ValueError):
        verify_match(raw,raw|{"frames":"changed"})
    with pytest.raises(ValueError):
        summarize(raw|{"samples":[]})
