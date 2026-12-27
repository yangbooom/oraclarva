import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_pdm_routes import gaps, support


def test_censored_gaps():
    assert gaps([8000,14120,20500],40000)==(260,19500)
    assert gaps([],40000)==(0,40000)
    assert gaps([2000],40000)==(0,38000)


def test_direction_requires_same_seeds():
    a=np.array([1,1,1,1,1,0])
    b=np.array([0,1,1,1,1,1])
    assert not support(a,b)['passed']
    assert support(a,a)['passed']
    assert not support(np.array([1,1,1,1,1,-9]))['passed']
    with pytest.raises(ValueError):
        support(a[:5])


def test_event_windows_skip_startup_and_overlap():
    from pdm_motion import windows, project
    e=np.zeros(25)
    e[[0,4,5,6,9,10,16,21]]=1
    assert windows(e,5)==[5,10,16]
    x=np.zeros((10,54))
    x[:,:39:3]=np.arange(10)[:,None]*1e-6-np.arange(13)*1e-4
    np.testing.assert_allclose(project(x),[0]+[1]*9)


def test_route_depth_contact_threshold_and_cycles():
    from trace_thoracic_inputs import paths
    graph={'a':{'b':3,'c':1},'b':{'a':3,'c':2},'c':{'d':4}}
    assert paths(graph,'a','d',2)==[['a','b','c','d']]
    assert paths(graph,'a','d',2,depth=2)==[]
    assert paths(graph,'a','d',1,depth=2)==[['a','c','d']]
