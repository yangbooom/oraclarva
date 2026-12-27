from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_threshold import specificity


def test_time_control_direction():
    v=np.zeros((6,2,2,12,2,5))
    v[:,0,0,1,0,0]=3
    v[:,1,1,1,1,0]=2
    v[:,1,0,1,:,0]=1000
    u=np.zeros((6,2,2,5))
    u[:,0,0,0]=1
    u[:,1,1,0]=3
    result=specificity(v,u)
    assert result['mean']==[2,-1]
    assert result['positive']==[6,0]


def test_motion_requires_same_five_and_both_signs():
    from threshold_motion import assess
    x=np.zeros((6,2,2,2,2))
    x[:5,:,0,0,1]=1
    x[1:,:,1,1,1]=2
    r=assess(x)
    assert r['positive']==[5,5] and r['both']==4 and not r['supported']
    x[0,:,1,1,0]=-1
    assert assess(x)['supported']
    x[:,:,:,0,:]=x[:,:,:,1,:]
    assert not assess(x)['supported']
