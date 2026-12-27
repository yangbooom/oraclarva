import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_relay_onset import metrics


def test_input_censoring_and_units():
    d=dict(positive=-1,background=109,spike=110,orn=110,downstream=13,delta=.002)
    r={'concentration':10,'0':d}
    np.testing.assert_allclose(metrics(r,0),[10,.9,.1,2,.002,1,1,13])
    d['positive']=105
    np.testing.assert_allclose(metrics(r,0),[10,.5,.5,2,.002,0,1,13])
    d['orn']=130
    with pytest.raises(ValueError):
        metrics(r,0)
