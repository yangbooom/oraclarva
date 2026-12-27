from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_onset import first,summarize


def test_bilateral_window():
    c=np.zeros((2002,2))
    c[1,0]=.01
    c[2:]=.01
    assert first(c)==2
    assert first(c[:-1])==-1
    c[:,1]=.003
    assert first(c)==-1


def test_order_weight_odor_orientation_and_missing_seed():
    starts=np.full((6,2,2,2),-1)
    starts[0,0]=1
    starts[0,1,0,0]=0
    panel=np.full((*starts.shape,2,2,2,2,3,3),np.nan)
    panel[starts>=0]=0
    for i,j,d in np.argwhere(starts[0]>=0):
        panel[0,i,j,d,:,0,0,0,0]=[1+2*i,-1,0]
        panel[0,i,j,d,:,1,0,1,0]=[1,-1,0]
    r=summarize(panel,starts)
    assert r['both']==[1,0]
    assert r['mean'][0][0]==[2,-1,0]
    assert r['eligible']==[5,0,0,0,0,0]
    starts[0,1]=-1
    with pytest.raises(ValueError,match='unbalanced'):
        summarize(panel,starts)
