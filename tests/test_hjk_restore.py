import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from probe_hjk_restore import reset, balance


def test_only_target():
    w = csr_matrix([[1., -2., 3.], [0., 1., 2.], [0., 0., 0.]])
    out,n = reset(w,np.array([0]),np.array([1,2]),[0],np.array([[-4.,6.]]))
    assert n == 1 and w[0,1] == -2.
    np.testing.assert_array_equal(out.toarray(), [[1,-4,3],[0,1,2],[0,0,0]])


def test_order():
    x={(s,i,g): 10*i+(g=='B+') for s in range(6) for i in (1,2) for g in ('A+','B+')}
    np.testing.assert_array_equal(balance(x),np.ones(6))
