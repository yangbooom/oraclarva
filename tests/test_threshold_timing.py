import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from threshold_timing import bins, temporal


def test_gate_decay_and_count_alignment():
    x=np.zeros((20000,55),dtype=np.uint8)
    x[499,4]=2
    x[500,7]=1
    x[501,8]=2
    q,g=bins(x,[0],[1])
    assert q[0,1]==2 and q[1,0]==-1
    assert g[499]==2 and g[999]==pytest.approx(2/np.e)


def test_difference_of_odors_before_temporal_sum():
    v=np.zeros((6,2,40,8))
    v[:,0,:2,1]=[4,-2]
    v[:,1,:2,1]=[-2,4]
    x=temporal(v)
    assert x['common'][1]==12 and x['specific'][1]==36
    assert x['integrated_specific'][1]==0


def test_recall_net_keeps_same_history_for_both_odors():
    from score_threshold_sensory import net
    x=np.zeros((6,2,2,2,2,3,8))
    x[:,:,0,0,:,:2,0]=3
    x[:,:,0,0,:,2,0]=2
    x[:,:,1,1,:,:2,0]=1
    x[:,:,0,0,:,:2,1]=-1
    x[:,:,1,1,:,:2,1]=-1
    assert net(x)['joint']==6
    x[0,0,0,0,0,0,0]=np.nan
    with pytest.raises(ValueError):
        net(x)
