from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from cast_intervals import permute


def test_preserve_interval_multiplicity_and_boundary():
    train = np.array([0,1,0,2,1,0,0,1,0],dtype=np.uint8)
    def pairs(v):
        t = np.flatnonzero(v)
        return sorted(zip(np.diff(t), v[t[1:]]))
    out = permute(train,np.random.default_rng(6))
    assert pairs(out) == pairs(train)
    assert out.sum() == train.sum() and out[1] == 1 and np.flatnonzero(out)[-1] == 7
    with pytest.raises(ValueError):
        permute(np.zeros(10), np.random.default_rng(6))
