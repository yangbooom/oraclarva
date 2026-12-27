from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_divergence import measure


def test_shared_then_specific():
    x=np.zeros((2,2,10,46))
    x[0,:,2:,1]=1e-6
    x[0,0,5:,1]=2e-6
    x[0,:,1,45]=1
    r=measure(x,-1)
    assert (r['reward'],r['odor'],r['interaction'])==(2,5,5)
    assert r['common_first'] and r['cast']==1 and r['wave']==10
    assert r['aligned']==pytest.approx(-1/13)


def test_no_odor_and_censor():
    x=np.zeros((2,2,10,46))
    x[0,:,3:,1]=1
    assert measure(x,1)['interaction']==10
    assert measure(x,1)['aligned']==0
    assert not measure(x*0,1)['common_first']
    with pytest.raises(ValueError):
        measure(x,0)


def test_shared_wave_is_not_odor_specific():
    x=np.zeros((2,2,10,46))
    x[0,:,1,44]=1
    x[0,1,3,40]=1
    x[0,0,4,45]=1
    r=measure(x,1)
    assert r['wave']==1 and r['first_cells']==[6]
    assert r['interaction_wave']==3 and r['interaction_cast']==4


def test_reciprocal_matches_original_endpoint():
    from retention_divergence import reciprocal
    from score_retention_motion import score
    x=np.random.default_rng(123).normal(size=(6,2,2,2,2,2,2))
    gain=x[:,:,:,:,0]-x[:,:,:,:,1]
    aligned=(gain[...,0]-gain[...,1])*[-1,1]
    expected=np.sum(score(x,np.zeros((6,2,4)))['seed'],axis=1)
    np.testing.assert_allclose(reciprocal(aligned),expected,atol=1e-12)
