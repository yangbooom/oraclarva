from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from matched_saturation import masks,before,first
from score_odor_occupancy import compare


def test_boundary_is_not_event_probability():
    c=np.array([[1.,1.],[1.,1.],[0.,0.]])
    m=masks(c)
    assert m[:,0].all() and not m[:,1].any()
    m=masks(np.array([[.1,.2],[.4,.2]]))
    assert not m[:,0].any() and first(m[:,1])==1 and first(m[:,2])==2
    assert before([2,3],0)==0 and before([2,3],2)==3


def test_paired_gate():
    x=np.zeros((6,2))
    y=np.ones_like(x)
    y[0]=-1
    assert compare(x,y)['supported']
    y[1]=0
    assert not compare(x,y)['supported']
    with pytest.raises(ValueError):
        compare(x,y[:5])


def test_missing_depression_and_background_subtraction():
    from matched_kc_recall import enrich
    spikes=np.array([[[5,1],[1,1]]])
    w=np.ones((2,1))
    assert np.isnan(enrich(spikes,w,w)).all()
    np.testing.assert_array_equal(enrich(spikes,w*.5,w),[0])
    np.testing.assert_array_equal(enrich(spikes,np.array([[0],[1]]),w),[2])
