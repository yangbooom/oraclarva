import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from kc_drive import decompose


def test_symmetric_drive():
    n=np.array([[[3.,1.],[5.,0.]],[[1.,2.],[1.,0.]]])
    w=np.array([[[3.,1.],[0.,2.]],[[1.,1.],[0.,1.]]])
    weight,activity,total=decompose(n,w)
    np.testing.assert_array_equal(weight,[[4,1.5],[6,0]])
    np.testing.assert_array_equal(total,n[0]@w[0]-n[1]@w[1])
    np.testing.assert_allclose(weight+activity,total)
    with pytest.raises(ValueError):
        decompose(n[:1],w)


def test_overlapping_dan():
    from oraclarva.brain_kernel import apportion
    out=np.zeros((3,1,1))
    apportion(out,0,0,-4.,np.array([10.,9.,7.]),8.,np.array([[1.],[6.],[9.]]),8.)
    np.testing.assert_array_equal(out[:,0,0],[-1.,-3.,0.])
