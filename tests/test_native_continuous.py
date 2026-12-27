"""Synthetic record and static driver checks only. Never run a full trial here."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from check_native_continuous import decode, compare


def test_preserved_state_and_probe_readout():
    km = np.array([[1.,.2],[0.,.3]])
    frozen = km*.5
    counts = np.array([2,3,5],dtype="<i8")
    xyz = np.zeros((13,3))
    end = xyz.copy()
    end[:,1] = 1e-6
    def raw(last, ticks=380000):
        return b"".join(x.tobytes() for x in (km,frozen,last,counts,xyz,end,np.array([5,ticks],dtype="<i8")))
    row = decode(raw(frozen),3,(2,2),0,"B+",True,-1)
    assert row["training"]=={k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in
                             (("km",frozen),("counts",counts),("pose",xyz))}
    assert row["delta_um"]==pytest.approx(1.) and row["changed"]==3 and row["pdm"]==5
    assert compare(row,row)["exact"]
    assert not compare(row,row|{"pdm":6})["exact"]
    assert not compare(row,row|{"training":row["training"]|{"counts":"bad"}})["exact"]
    for malformed in (raw(km),raw(frozen,379999),raw(frozen)[:-8],raw(frozen)+b"x"):
        with pytest.raises(ValueError):
            decode(malformed,3,(2,2),0,"B+",True,-1)
    with pytest.raises(ValueError):
        decode(raw(frozen),3,(2,2),0,"B+",False,-1)


def test_separate_continuous_loop_has_no_trial_reset():
    source = (ROOT/"native/research_continuous.cpp").read_text()
    assert "ConditionBrain(" not in source and "ResetTrial(" not in source
    assert "plastic.learn = false" in source and "pending_[4]" in source
