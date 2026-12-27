import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from forward_heading import measure


def test_heading_absent_vs_reversed():
    x=np.zeros((20000,46))
    x[:,3]=1
    assert measure(x,1)==(0,None,None,0)
    x[50:100,1]=-.1
    x[100:,1]=.1
    for k in (-1,1):
        assert measure(x,k)==(-1,51,101,1)
