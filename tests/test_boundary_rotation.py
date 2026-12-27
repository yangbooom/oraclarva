import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from boundary_rotation import split
from boundary_follow import follow
from boundary_factorial import effects
from wave_follow import trace, summarize


def test_rigid_and_shape():
    line = np.column_stack((np.arange(12,-1,-1),np.zeros(13)))
    for anchor in ("tail","rear"):
        np.testing.assert_allclose(split(np.stack((line,line+[1,2])),anchor),[[2,0,0]])
    np.testing.assert_allclose(split(np.stack((line,line[:,::-1])),"tail"),[[0,6,0]])
    head = line.copy()
    head[0,1] = 13
    np.testing.assert_allclose(split(np.stack((line,head)),"rear"),[[0,0,1]])
    with pytest.raises(ValueError):
        split(np.zeros((2,13,2)),"rear")


def test_sweep_cutoffs():
    rear = np.array([170,170,170,-175,-160,-160,-160])
    front = np.array([170,-145,-140,-155,-160,140,140])
    assert follow(front,rear,[],6)["status"]=="censored"
    assert follow(rear,rear,[])["status"]=="absent"
    rows = trace(front,rear,[(20,30),(21,31),(32,41)])
    assert rows[0]["samples"]==[dict(ms=40,turn=30,error=20,aligned=0,front_loss=20)]
    assert rows[1]["samples"]==[]
    assert summarize([dict(seed=0,**r) for r in rows])[1]["count"]==0


def test_factorial_requires_both_backgrounds():
    v = np.tile([0.,-1.,1.,0.],(6,1))
    v[0,3] = 1
    assert effects(v)["conductance"]["supported"]
    assert not effects(v)["boundary"]["supported"]
    v[1,1] = 0
    assert not effects(v)["conductance"]["supported"]
    with pytest.raises(ValueError):
        effects(v[:-1])
    v[0,1] = np.nan
    with pytest.raises(ValueError):
        effects(v)
