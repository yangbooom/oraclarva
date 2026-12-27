from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_bilateral import asymmetry,pair,summarize,wave_info


def test_activation_amplitude_not_baseline():
    a=np.zeros((3,3,2))
    assert asymmetry(a) is None
    a[1,:,0]=.6
    a[2,:,1]=.2
    a[:,:,1]+=.5
    assert asymmetry(a)==pytest.approx(.5)
    assert asymmetry(a[:,:,::-1])==pytest.approx(.5)


def test_tail_at_pre_wave_axis_and_delayed_a6():
    x=np.zeros((6,58))
    x[:,18]=1e-3
    x[4,36]=.1e-3
    x[2,52:58]=[.2,.6]*3
    r=wave_info(x,1,5)
    assert r['tail']==pytest.approx(100.)
    assert r['asym']==pytest.approx(.5)


def test_within_trial_control_matching_and_incomplete_groups():
    r=dict(kind='first',lo=8,asym=.4,tail=10,period=5000,bend=0)
    c=dict(r,kind='control',lo=2,asym=.1,tail=20)
    assert pair([r])==[]
    pick,=pair([r,dict(c,lo=1,bend=30),dict(c,lo=3),c])
    assert pick['control']==2 and pick['tail']==-10
    records=[dict(seed=s,sign=k,pairs=[pick]) for s in range(6) for k in (-1,1)]
    assert summarize(records)['decision']=='insufficient'
    for trial in records:
        trial['pairs'] = [pick,dict(pick,kind='second',tail=-2,asym=.01)]
    assert summarize(records)['decision']=='supported'
    with pytest.raises(ValueError):
        summarize(records[:-1])


def test_overlap_requires_both_groups_and_keeps_zero_asymmetry():
    from describe_sweep_overlap import difference
    a=dict(kind='overlap',asym=.5,tail=20,period=5000)
    b=dict(kind='control',asym=0.,tail=60,period=4900)
    assert difference([a,dict(b,asym=None)]) is None
    assert difference([a,b])==dict(during=1,other=1,asym=.5,tail=-40,period=100)
