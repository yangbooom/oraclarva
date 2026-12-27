import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_restart_probe import compare


def test_ignore_truncated_and_responsive_inputs():
    x=np.zeros((2000,105))
    x[[1,1500],63]=1
    x[581,43]=1
    with pytest.raises(ValueError):
        compare(x,x)


def test_no_direct_attribution_after_early_divergence():
    x=np.zeros((2000,105))
    x[10,63]=x[550,97]=1
    y=x.copy()
    y[582,43]=1
    assert compare(x,y)['latency']==2
    assert compare(x,y)['prior43']==30
    y[579,0]=1
    assert compare(x,y)['latency'] is None
