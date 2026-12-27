import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_cross_seed import compare


def test_censors_at_first_cast_separately():
    ref=np.zeros((20000,2,9),dtype=np.int64)
    x=ref.copy()
    x[0,:,0]=1
    x[4,0,5]=1
    x[4,:,4]=1
    a,b=compare(x,ref)
    assert a==dict(cast=4,steer=0,pdm=None,any_dn=0)
    assert b==dict(cast=None,steer=0,pdm=4,any_dn=0)
    with pytest.raises(ValueError):
        compare(x[:-1],ref)
    x[4,0,5]=2
    with pytest.raises(ValueError):
        compare(x,ref)


def test_channels_are_independent_and_keep_time():
    from cross_seed_channels import panel, report
    a=np.arange(9).reshape(3,3)
    b=a+10
    out=panel(a,b)
    np.testing.assert_array_equal(out[0],a)
    np.testing.assert_array_equal(out[3],b)
    np.testing.assert_array_equal(out[1],a+[10,10,0])
    np.testing.assert_array_equal(out[2],a+[0,0,10])
    with pytest.raises(ValueError):
        panel(a,b[:2])
    with pytest.raises(ValueError):
        report(out)
