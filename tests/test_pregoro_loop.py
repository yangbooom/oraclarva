from pathlib import Path
import struct
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from pregoro_loop import remove_pair
from score_pregoro import trains


def test_remove_only_two_projection_entries():
    header=b'OLORN001'+bytes(36)+5*struct.pack('<II',1,2)
    suffix=b'unchanged PDM and RNG state'
    blob=header+struct.pack('<30I',29,*range(29))+suffix
    expected=header+struct.pack('<28I',27,*[i for i in range(29) if i not in (2,19)])+suffix
    assert remove_pair(blob,[19,2])==expected
    for bad in ([2,2],[2,33]):
        with pytest.raises(ValueError):
            remove_pair(blob,bad)


def test_disjoint_waves_and_inclusive_delays():
    x=np.zeros((6000,46))
    x[[0,1,2000],43]=1
    for j in range(1,5):
        x[[300*j,2000+900*j],43-j]=1
    assert trains(x)==[(0,300,600,900,1200),(2000,2900,3800,4700,5600)]
    x[2900,42]=0
    x[2901,42]=1
    assert len(trains(x))==1
    x[300,42]=0
    x[299,42]=1
    assert not trains(x)


def test_pair_thresholds_match_direct_recurrence_through_first_spike_loss():
    from itertools import combinations
    from pregoro_pairs import losses
    rng=np.random.default_rng(343)
    counts=rng.integers(0,2,(150,5))
    pairs=np.array(list(combinations(range(5),2)))

    def simulate(keep):
        current=0.
        v=-.065
        ref=0
        spikes=np.zeros(len(counts),bool)
        voltage=np.empty(len(counts))
        for t,c in enumerate(counts):
            current=(current+c[keep].sum()*1.5e-10)*np.exp(-.2)
            if ref:
                ref-=1
            else:
                v+=.05*(-.065-v+1e8*current)
            voltage[t]=v
            if v>=-.05:
                spikes[t]=True
                v=-.065
                ref=2
        return spikes,voltage

    original,v=simulate(np.arange(5))
    assert original.sum()>2
    expected=[]
    for pair in pairs:
        cut,_=simulate(np.setdiff1d(np.arange(5),pair))
        changed=np.flatnonzero(cut!=original)
        expected.append(changed[0] if len(changed) else -1)
    np.testing.assert_array_equal(losses(counts,original,v,pairs),expected)
