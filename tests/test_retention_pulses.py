import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_pulses import summarize
from probe_memory_transfer import square_rates


def test_square_default_and_equal_area():
    for ms in (999,1000,1999,2000,2999,3000):
        assert square_rates(ms,[7])==({7:150.} if 1000<=ms<3000 else {})
    for rate,width in [(75,2000),(150,1000)]:
        assert sum(square_rates(ms,[7],rate,width).get(7,0) for ms in range(4000))==150000


def test_pulse_signs_and_same_seed_gate():
    x=np.zeros((6,2,2,2,2,2,2,2,6))
    for i in (0,1):
        x[:,:,:,i,0,i,0,1,:3]=[4,1,-2]
    x[0,:,:,0,0,0,0,1,0]=0
    assert summarize(x)['supported']==[[False,True],[False,False]]
    x[1,:,:,1,0,1,0,1,2]=0
    assert summarize(x)['joint'][0][1]==4
    with pytest.raises(ValueError):
        summarize(x[:-1])
