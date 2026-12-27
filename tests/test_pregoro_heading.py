import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from pregoro_heading import metrics


def test_head_shift_is_separate_from_posterior_rotation():
    x=np.zeros((20000,46))
    x[:,36]=-1e-4
    x[-1,1]=13e-6
    end,avg=metrics(x)
    np.testing.assert_allclose(end,[1,0,1,0])
    np.testing.assert_allclose(avg,end/5000)
    x[:,36]=0
    with pytest.raises(ValueError):
        metrics(x)
    x[:,37]=1e-4
    assert metrics(x)[0,-1]==-1
