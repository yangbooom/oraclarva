import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from event150 import change
from score_event150_behavior import preference


def test_both_pools_and_preserve_fibers():
    before='348 1500.0 1.0\nother 1500.0\n174 1500.0 1.0\n'
    assert change(before)=='348 150.0 1.0\nother 1500.0\n174 150.0 1.0\n'
    for bad in (before+before,before.split('174')[0],change(before)):
        with pytest.raises(ValueError):
            change(bad)


def test_joint_prefers_positive_over_better_but_negative():
    x=np.zeros((6,2,2,2))
    x[:5,1,0,1]=1
    assert preference(x)['supported']
    x[0,0,0,1]=2
    assert not preference(x)['supported']
    x[:,1,1,1]=4
    assert not preference(x)['supported']
    with pytest.raises(ValueError):
        preference(x[:-1])


def test_signed_motion_before_rotation():
    from event150_motion import split
    p=np.zeros((12000,13,2))
    p[:,6,0]=1
    p[1:,:,0]+=3
    p[2:,:,0]-=1
    np.testing.assert_allclose(split(p),[3,1,2])
    with pytest.raises(ValueError):
        split(p[:-1])
