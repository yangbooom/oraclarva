from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from check_mobile_control_clamp import check_bounds, candidate_xml, summarize


def test_optimization_preconditions():
    bounds=np.tile([0.,1.],(499,1))
    check_bounds(bounds,np.ones(499))
    for wrong in (np.zeros_like(bounds), bounds[:460], bounds+.001):
        with pytest.raises(ValueError):
            check_bounds(wrong,np.ones(499))
    with pytest.raises(ValueError):
        check_bounds(bounds,np.zeros(499))
    src='<mujoco><option timestep="0.0001"/></mujoco>'
    assert candidate_xml(src)=='<mujoco><option timestep="0.0001"><flag clampctrl="disable"/></option></mujoco>'
    with pytest.raises(ValueError):
        candidate_xml(candidate_xml(src))


def test_paired_estimate():
    result=summarize([[10,9],[11,10],[9,10],[10,11]])
    assert result["paired_wins"]==2 and result["change_pct"]==0
    with pytest.raises(ValueError):
        summarize([[10,0]])
