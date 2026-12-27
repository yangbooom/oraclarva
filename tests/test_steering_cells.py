import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_steering_cells import lead


def test_lead_excludes_current_tick_and_balances_sides():
    counts=np.zeros((4000,2))
    casts=np.zeros_like(counts)
    casts[[500,1500],0]=1
    casts[2500,1]=1
    counts[[0,500,1000],0]=1
    counts[2499,1]=1
    assert lead(counts,casts)['value']==pytest.approx(1.)
    assert lead(counts[:,::-1],casts[:,::-1])['value']==pytest.approx(1.)


def test_no_available_history():
    casts=np.zeros((1000,2))
    casts[499,0]=1
    assert lead(casts,casts)['value'] is None


def test_first_spike_bound_covers_within_bin_jitter():
    from thoracic_bound import upper
    rng=np.random.default_rng(20)
    events=rng.uniform(0,.2,(500,3))
    bins=events.reshape(50,10,3).sum(1)
    limit=upper(np.vstack([bins,np.zeros(3)]))
    g=np.zeros(3)
    v=np.zeros(3)
    for row in events:
        g+=row
        v+=.005*(g-v)
        assert (g<=limit).all() and (v<=limit).all()
        g*=np.exp(-.02)
    with pytest.raises(ValueError):
        upper(-bins)
