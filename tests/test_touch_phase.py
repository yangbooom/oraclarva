import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_touch_phase import describe, contrast


@pytest.mark.parametrize('start',[12000,14500])
def test_aligned_touch(start):
    x = np.zeros((40000,46))
    events = np.zeros((40000,344),np.uint8)
    x[:,:39:3] = -np.arange(13)*1e-4
    x[start:,:39:3] -= 25e-6
    x[start+10000:,:39:3] += 32e-6
    events[start+13,11] = 1
    for i in range(6):
        for t in (6,2010):
            events[start+t+i*592,25+i] = 1
    r = describe(x,events,start,1e-4)
    assert r['latency']==13 and r['trains']==2
    assert r['backup']==pytest.approx(-25)
    assert r['resume']==pytest.approx(32)
    assert r['pre_ms']==0 and r['success']
    events[start+6,25]=0
    assert describe(x,events,start,1e-4)['trains'] is None


def test_pair_orientation():
    a,b = dict(pre_ms=22,latency=10),dict(pre_ms=10,latency=20)
    assert contrast(a,b)==contrast(b,a)==-10
    assert contrast(a,a) is None
    assert contrast(a,dict(b,latency=None)) is None


def test_spontaneous_window_offset_and_alignment():
    from phase_spontaneous import compare
    x=np.zeros((40000,46))
    x[:,0]=1e-4
    free=x[::10,:39].reshape(-1,13,3)[:,:,:2].astype(np.float32)*1e6
    x[12000:,:39:3]-=5e-6
    x[22000:,:39:3]-=7e-6
    row=compare(x,free,12000)
    assert row['diff']==pytest.approx(-7)
    assert row['offset']==pytest.approx(-2)
    free[100,0,1]=1
    with pytest.raises(AssertionError):
        compare(x,free,12000)


def test_transient_does_not_change_endpoint():
    from touch_transient import transient
    x = np.zeros((40000,46))
    x[:,0]=1e-4
    x[12000:12500,:39:3]-=30e-6
    row=transient(x,12000)
    assert row['first_ms']==1 and row['below_ms']==500
    assert row['endpoint']==0
