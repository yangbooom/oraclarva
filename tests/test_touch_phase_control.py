import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_touch_phase_control import analyze


def test_phase_contrasts():
    x = np.zeros((6,2,3,2))
    x[:,1,:,0] = [-21,-20,-30]
    x[:,1,:,1] = 20
    x[1,1,0,1] = 21
    x[2,1,2,0] = 200
    r = analyze(x)
    assert r['retreat']==[[0,0,0],[6,0,5]]
    assert r['resume']==[[0,0,0],[1,0,0]]
    assert r['support']==[True,True,False]
    assert r['interaction'][0]==[-1,10]
    with pytest.raises(ValueError):
        analyze(x[:-1])


def test_divergence_ignores_height_and_preexisting_offsets_fail():
    from touch_phase_divergence import compare
    a=np.zeros((40000,46))
    b=a.copy()
    b[12000,2]=1e-4
    b[12002,45]=1
    b[12005,39]=1
    b[12009,1]=1e-6
    assert compare(a,b,12000)==dict(cast=2,forward=5,motion=9,peak=1.)
    b[100,0]=1e-6
    with pytest.raises(AssertionError):
        compare(a,b,12000)


def test_shortening_window_starts_after_pre_step():
    from reverse_shortening import metrics
    x=np.zeros((40000,46))
    x[:,:39:3]=-np.arange(13)*1e-4
    e=np.zeros((40000,344),np.uint8)
    e[12000,25:31]=1
    x[12000,15]=x[12000,12]-5e-5
    result=metrics(x,e,12000,np.full(6,1e-4))
    assert result['shortening'][0]==pytest.approx(50.)
