import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_gap_trace import fractions
from score_gap_reset import projection
from score_gap_recall import first_odor_effect,NAMES


def test_exclude_pre_reward_and_omission_from_trace_fraction():
    x=np.zeros((6,2,3,3,6,9))
    x[:,:,2,:,:,7]=100
    x[:,:,:,:,1,7]=100
    x[:,0,0,0,2,7:9]=[4,3]
    x[:,0,1,0,3,7:9]=[6,2]
    y=fractions(x)
    assert np.all(y[:,0]==.5) and np.isnan(y[:,1]).all()


def test_first_odor_reverses_with_order():
    w=np.array([[2,1],[1,0]])
    spikes=np.array([[5,3],[2,6]])
    assert projection(w,spikes,0)==6 and projection(w,spikes,1)==-6
    x=np.zeros((6,2,2,2,2,len(NAMES)))
    x[:,:,:,0]=4
    y=first_odor_effect(x)
    assert np.all(y[:,0]==4) and np.all(y[:,1]==-4)
