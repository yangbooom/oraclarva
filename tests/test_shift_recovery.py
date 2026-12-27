import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from shift_recovery import summarize
from matched_wave_order import audit


def test_incomplete_wave_and_cutoff():
    x=np.zeros((40000,46))
    x[[29000,30000],43]=1
    assert summarize(x) is None
    x[31000,43]=1
    for i in range(4):
        x[30100+i,42-i]=1
    assert summarize(x)==dict(a=30000,b=31000,order='4321',offsets=[100,101,102,103])


def test_missing_distinct_from_abnormal():
    x=np.zeros((20000,46))
    assert audit(x)==({},())
    x[[0,100],43]=1
    x[[1,2],39]=1
    assert audit(x)==({'11':1},((0,100,'11'),))
