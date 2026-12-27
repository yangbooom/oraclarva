"""Saved brain crawl traces use 10 ms samples and 1 ms spike times."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_brain_slip import analyze_trace  # noqa: E402


def trace():
    xy = np.zeros((7, 13, 2))
    xy[0] = 100  # outside the first interval
    xy[2, 3, 0] = -8
    xy[2, 12, 0] = -100
    xy[3, :, 0] = 10
    xy[5, 10, 1] = -16
    xy[6, :, 1] = 10
    return dict(nodes_um=xy, casts=np.array([31, 61]), spikes_A6=[0, 2, 3],
                spikes_A5=[1, 31, 61], spikes_A4=[5, 35], spikes_A3=[10, 40],
                spikes_A2=[15, 45], spikes_A1=[20, 50])


def test_rotating_axis_half_open_cast_windows_and_boundary_mean():
    result = analyze_trace(trace())
    assert result["straight_cycles"]["slip_um"] == 1
    assert result["cast_cycles"]["slip_um"] == 2
    assert result["all_cycles"]["cycles"] == 2
    assert result["all_cycles"]["slip_um"] == 1.5
    assert result["all_cycles"]["node_slip_um"][12] == 50


def test_empty_group_and_undefined_axis():
    data = trace()
    data["casts"] = np.array([])
    assert analyze_trace(data)["cast_cycles"] is None
    data["nodes_um"][3] = 0
    with pytest.raises(ValueError, match="axis"):
        analyze_trace(data)
