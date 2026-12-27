import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_matched_odor_cross import summarize,NAMES


def test_reciprocal_requires_same_five_seeds_and_removes_shared_bias():
    x=np.zeros((6,2,2,3,2,2,len(NAMES)))
    x[:,:,:,:,0]+=100
    for arm in (0,1):
        x[:,:,:,arm,arm,:,0]+=48
        x[:,:,:,arm,arm,:,1]-=1
    assert summarize(x)['supported']
    x[0,:,:,0,0,:,0]-=48
    x[1,:,:,1,1,:,1]+=1
    r=summarize(x)
    assert r['joint']==4 and not r['supported']
    assert r['metrics']['value48']['seed'][0]==[0,1]
    with pytest.raises(ValueError):
        summarize(x[:5])
