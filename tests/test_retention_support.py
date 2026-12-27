import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_support import support


def test_requires_same_dan():
    dk=np.eye(2)
    dm=np.array([[1,0,0],[0,1,0]])
    change=np.array([[1.,2.,0.],[3.,0.,0.]])
    assert support(dk,dm,change)==[3,2,6.,5.]
    change[0,2]=1
    with pytest.raises(ValueError):
        support(dk,dm,change)


def test_no_dan_no_loss():
    d=np.zeros((0,2))
    assert support(d,d,np.zeros((2,2)))==[0,0,0.,0.]
    with pytest.raises(ValueError):
        support(d,d,np.eye(2))
