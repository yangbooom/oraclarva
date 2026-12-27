import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_matched_field import classify,summary,ORDERS,ARMS
from score_matched_hold_cut import contrast


def test_between_peaks_excludes_boundaries():
    bend=np.zeros(100)
    bend[15:20]=25
    bend[42:48]=22
    cast=np.zeros(100)
    cast[[15,42]]=1
    a1=np.zeros(100)
    a1[[0,90]]=1
    r=classify(bend,cast,a1)
    assert r['status']=='eligible' and r['phase']==42/90
    cast[41]=1
    assert classify(bend,cast,a1)['status']=='detected'
    cast[41]=0
    bend[42:48]*=-1
    assert classify(bend,cast,a1)['status']=='opposite'


def test_phase_is_seed_balanced():
    r=[dict(seed=s,status='eligible',phase=.44) for s in range(5)]
    assert summary(r)['supported']
    assert not summary(r[:4]*10)['supported']
    assert summary([])['R'] is None


def test_requires_both_absolute_and_incremental_contrasts():
    base={(s,o,a,k):0. for s in range(6) for o in ORDERS for a in ARMS for k in (-1,1)}
    candidate=base.copy()
    for s in range(5):
        candidate[s,'AB','B+',1]=5
    assert contrast([base,candidate])['supported']
    assert not contrast([candidate,candidate])['supported']
    del candidate[0,'AB','omit',1]
    with pytest.raises(ValueError):
        contrast([base,candidate])
