from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_sugar_b import measure,summarize,motor


def test_same_seeds_both_odors():
    x=np.zeros((6,2,2,2,3))
    x[1:,0,:,:,0]=3
    x[:-1,1,:,:,1]=4
    r=summarize(x)
    assert r['joint']==4 and not r['supported']
    assert r['A_specific']['positive']==r['B_specific']['positive']==5
    x[0,0,:,:,0]=3
    assert summarize(x)['supported']
    x[0,0,0,0,0]=np.nan
    with pytest.raises(ValueError):
        summarize(x)


def test_suppression_is_not_specificity():
    x=np.zeros((6,2,2,2,3))
    x[...,1]=-3
    r=summarize(x)
    assert r['B_specific']['mean']==0
    assert motor(r,r)['supported']
    x[:2,0,:,:,1]=0
    assert not motor(r,summarize(x))['supported']


def test_distance_sums_path_not_endpoint():
    x=np.zeros((20000,46))
    x[:,:39:3]=np.arange(13)*-1e-4
    x[100:200,1:39:3]=1e-6
    r=measure(x)
    assert r['distance']==pytest.approx(2)
    assert r['center']==0 and r['waves']==0
    with pytest.raises(ValueError):
        measure(x[:-1])


def test_common_kc_uses_signed_input_and_per_cell_mean():
    from sugar_kc import project,score
    v=project(np.array([-2,3]),np.array([[1.,3.,0.],[0.,0.,-2.]]),[0,1],[2])
    assert v==[-4,-6,2]
    x=np.zeros((6,2,2,2,2,2,3))
    x[:5,0,:,:,0,0,2]=2
    x[1:,0,:,:,1,1,2]=1
    assert score(x)['triangle']['joint']==4
    x[0,0,:,:,1,1,2]=1
    assert score(x)['triangle']['supported']
    assert not score(x)['square']['supported']
