from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_forward_reverse import compare


def test_reversal_sign_and_null():
    a=np.zeros((6,8,40,29))
    a[:,:,2,0]=1
    b=a.copy()
    b[0]*=-1
    b[1]=0
    b[2]=np.roll(b[2],1,axis=1)
    r=compare(a,b)
    np.testing.assert_array_equal(r[:,0],[-1,0,0,1,1,1])
    np.testing.assert_allclose(r[:,1],[0,0,1/39,0,0,0])
    np.testing.assert_array_equal(r[:,2],np.ones(6))
