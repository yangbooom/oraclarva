from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_balanced_kc import similarity


def test_timing_and_cell_identity():
    a=np.eye(2)
    x=np.stack((a,a[::-1],-a,np.zeros_like(a)))
    np.testing.assert_allclose(similarity(x,a),[1,0,-1,0])
    np.testing.assert_allclose(similarity(x,a,True),[1,1,-1,0])
