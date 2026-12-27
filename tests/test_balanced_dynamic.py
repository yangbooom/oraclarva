import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_balanced_dynamic import aligned


def test_contrast_cancels_background_and_aligns_odor_and_valence():
    p=np.zeros((6,2,5,2,7,8))
    p+=np.arange(5)[None,None,:,None,None,None]
    for g in range(4):
        p[:,:,1+g,g%2,:4,:]+=(-1 if g>=2 else 1)*(g+1)
    y=aligned(p,False)
    np.testing.assert_array_equal(y[0,:,:,0],[[1,2],[3,4]])
    np.testing.assert_array_equal(aligned(p,True),0)


def test_gap_subtraction_removes_shared_effect():
    from balanced_gap_score import compare
    p=np.zeros((6,2,5,2,7,8))
    p[:,:,3,0,:4,:]=-3
    g=p.copy()
    np.testing.assert_array_equal(compare(p,g),0)
    g[:,:,3,0,:4,:]=-1
    np.testing.assert_array_equal(compare(p,g)[:,1,0],2)
