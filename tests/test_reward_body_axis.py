import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from reward_body_axis import split


def test_axial_lateral_and_head_only():
    p=np.zeros((2,13,3))
    with pytest.raises(ValueError):
        split(p)
    p[:,:,0]=np.arange(13)
    p[1,:,1]=2
    np.testing.assert_allclose(split(p*1e-6),[2,0,2,0,0,2],atol=1e-12)
    p[:,:,0]=0
    p[:,:,1]+=np.arange(13)-6
    np.testing.assert_allclose(split(p*1e-6),[2,2,0,0,0,8],atol=1e-12)
    p[1,0,1]+=13
    np.testing.assert_allclose(split(p*1e-6),[3,2,0,1,0,8],atol=1e-12)
