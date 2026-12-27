from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_cast_recovery import check_gate


def test_only_preceding_weaker_side_drives_recovery():
    x=np.zeros((4,63))
    x[:,56]=.1
    x[:,58]=1.
    x[:3,54:56]=[[.1,0],[.0005,.1],[.2,.01]]
    x[:,57]=[0,0,.5,1]
    x[:,59]=[0,0,2e-9,4e-9]
    settings=[1e-5,1e5,1000,4e-9,4,3.35,3]
    check_gate(x,settings)
    x[2,60]=1
    with pytest.raises(AssertionError):
        check_gate(x,settings)
    x[3,59]=0
    check_gate(x,settings)
    x[1,57]=1
    with pytest.raises(AssertionError):
        check_gate(x,settings)
