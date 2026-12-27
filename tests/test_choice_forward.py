from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_choice_forward import decompose


def test_signed_cross_and_hidden_identity():
    x=np.zeros((2,2,2,4,34),dtype=np.uint8)
    x[0,0,0,0,5]=1
    x[0,0,1,0,6]=1
    x[1,1,0,1,5]=1
    x[1,1,1,1,6]=1
    x[...,3]=x[...,5:].sum(-1)
    v=decompose(x).sum(1)
    np.testing.assert_array_equal(v[:,3],0)
    np.testing.assert_array_equal(v[:,5:7],[[0,0],[1,-1]])
