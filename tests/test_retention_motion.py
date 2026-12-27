from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_retention_motion import score


def test_reciprocal_and_omission():
    x=np.zeros((6,2,2,2,2,2,2))
    x[:,:,:,:,0,1,:]=10
    x[:,:,:,:,1,1,:]=8
    x[:,:,:,0,0,1,0]+=1
    x[:,:,:,1,0,0,1]-=2
    x[5,:,:,1,0,0,1]+=3
    neural=np.ones((6,2,4))
    neural[:,:,1]=-1
    neural[0,1,1]=0
    r=score(x,neural)
    assert r['both']==5 and r['supported']
    assert r['neural_motion']==[6,4]
    np.testing.assert_allclose(r['mean'],[1,1.5])
    x[0,0,0,0,0,0,0]=np.nan
    with pytest.raises(ValueError):
        score(x,neural)


def test_omission_gain_is_not_reacquisition():
    from score_retention_motion import stages
    x=np.zeros((6,2,2,2,2,2,2))
    control=x.copy()
    control[:,:,:,0,0,1,0]=2
    x[:,:,:,0,0,1,0]=1
    x[:,:,:,0,1,1,0]=-2
    r=stages(np.full((6,2),3.),control,x)
    assert r['extinction']==[6,6]
    assert r['reacquisition']==[0,0]
    assert r['supported']==[False,False]
