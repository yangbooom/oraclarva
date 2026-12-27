from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from naive_cast import delay
from indexed_kinematics import components


def test_delayed_channels_do_not_wrap_or_clip():
    names=['PDM-DN','other','right','left']
    x=np.zeros((20000,4),np.int64)
    x[0]=[4,99,1,2]
    x[-1]=[7,0,7,7]
    out=delay(x,names)
    np.testing.assert_array_equal(out[1],[2,1,4])
    assert out.sum()==7
    x[1,2]=256
    with pytest.raises(ValueError):
        delay(x,names)


def test_heading_uses_preceding_pose():
    x=np.zeros((3,46))
    y=x[:,:39].reshape(3,13,3)
    y[:,:,1]=np.array([0.,3.,2.])[:,None]*1e-6
    y[:,6,1]+=1e-6
    y[:,12,1]-=1e-6
    v=components(x)
    assert v['forward']==pytest.approx(3.)
    assert v['backward']==pytest.approx(-1.)
    assert v['lateral']==pytest.approx(0.)
    y[0,6]=y[0,12]
    with pytest.raises(ValueError):
        components(x)
