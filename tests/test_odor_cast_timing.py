import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from odor_cast_timing import classify


def test_exchange_requires_both_arms_and_entire_prefix():
    x=np.zeros((5,6))
    x[3,0]=x[3,5]=1
    x[4,4]=2
    assert classify(x,3)=='recent'
    x[1,4]=2
    assert classify(x,3)=='mixed'
    x[1,4]=x[3,5]=0
    x[3,4]=1
    assert classify(x,3)=='earlier'


def test_phase_contrast_subtracts_odor_baseline_and_common_reward():
    from odor_phase import contrast
    x=np.zeros((3,2,20,3))
    x[:,1]+=20
    x[0]+=5
    x[1,1]+=4
    np.testing.assert_array_equal(contrast(x)[0],0)
    np.testing.assert_array_equal(contrast(x)[1],4)
