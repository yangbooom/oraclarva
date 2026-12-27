from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_sugar_cross import summary


def test_robust_requires_same_positive_seeds():
    x=np.zeros((6,2,2,3))
    x[1:,:,0,0]=10
    x[:-1,:,1,0]=10
    r=summary(x)
    assert r['joint']==4 and not r['robust']
    x[0,:,0,0]=10
    assert summary(x)['robust']
    x[2,0,1,1]=np.nan
    with pytest.raises(ValueError):
        summary(x)


def test_gap_cancels_only_in_contrast():
    x=np.zeros((6,2,2,3))
    x[:,:,:,0]=2
    y=x.copy()
    y[:,:,:,2]=3
    assert summary(x)['M4']==summary(y)['M4']
    assert summary(x)['A']['balanced']['supported']
    assert not summary(y)['A']['balanced']['supported']
    assert summary(y)['negative_B']['balanced']['supported']
