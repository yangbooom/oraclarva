from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from choice_recast import split


def test_side_swap_equal_union_and_same_tick():
    a=np.zeros((5,7))
    b=a.copy()
    a[2,5]=b[2,6]=1
    y=np.array([[0.,0.],[.2,.5],[1.,1.],[1.,2.],[2.,2.]])
    t,parts=split(a,b,y)
    assert tuple(t[:2])==(2,2)
    np.testing.assert_allclose(parts,[[.2,.5],[1.8,1.5]])
    t,parts=split(a,a,y)
    assert tuple(t[:2])==(5,2)
    np.testing.assert_array_equal(parts,[[2.,2.],[0.,0.]])


def test_crossed_paths():
    from choice_detector import classify
    x=np.zeros((5,4,20000),np.uint8)
    x[1:,3,1]=1
    x[[2,4],1,1]=1
    x[[3,4],2,1]=1
    np.testing.assert_array_equal(classify(x),np.arange(5))
