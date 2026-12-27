from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from recast_noise import order
from recast_gain import gate,measure
from score_recast_lesion import contrast


def test_noise_order_censoring():
    assert order([1,2,-1,-1,7],[2,1,2,-1,7])==[1,-1,-1,0,0]


def test_delivered_pdm_and_window_exclusion():
    np.testing.assert_allclose(gate([0,1,0]),[0,8,8*np.exp(-.002)])
    x=np.zeros((1100,7))
    x[9,5]=1
    low,blank,high=[x.copy() for _ in range(3)]
    low[10,4]=1
    high[12,6]=1
    blank[12,4]=10
    r=measure([low,blank,high])
    assert r['ms']==2
    np.testing.assert_allclose(r['pre'],[4*(1+np.exp(-.002)),0,4*(1+np.exp(-.002))])
    assert r['fixed'][0]<0
    high[0,6]=1
    with pytest.raises(ValueError):
        measure([low,blank,high])


def test_contrast_requires_both_groups_both_slots_and_gradients():
    d={(s,l,g,k): s+100*l+(g=='B+')*k*l for s in range(6)
       for l in (1,2) for g in ('A+','B+') for k in (-1,1)}
    np.testing.assert_array_equal(contrast(d),np.full(6,3))
    d.popitem()
    with pytest.raises(ValueError):
        contrast(d)


def test_recast_window_excludes_first_event_and_includes_second():
    from recast_history import interval
    assert interval([200,240],20000)==(201,241)
    assert interval([200,5000],20000)==(4001,5001)
    assert interval([19800],20000)==(19801,20000)
    assert interval([1200],20000)==(19000,20000)


def test_axial_factorial_splits_interaction_equally():
    from recast_forward import split
    x=np.array([[55,3,8],[55,4,65],[1,7,8],[1,8,71]])
    f,p,interaction=split(x)
    np.testing.assert_array_equal(f,[0,1,60])
    np.testing.assert_array_equal(p,[-54,4,3])
    np.testing.assert_array_equal(interaction,[0,0,6])
    np.testing.assert_array_equal(f+p,x[-1]-x[0])
