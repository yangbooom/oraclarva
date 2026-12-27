from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_delay import contrasts
import oraclarva.brain_sim as sim


def test_delay_signs_and_pairing():
    v=np.zeros((6,2,2,2))
    v[:,:,0,0]=1
    v[:,:,1,1]=2
    r=contrasts(v)
    assert r['A']['supported'] and r['B_negative']['supported']
    assert r['timing']['mean']==3 and r['gap']['mean']==-2
    with pytest.raises(ValueError):
        contrasts(v[:5])


@pytest.mark.parametrize('start',[0,70000])
def test_shift_exact_spike_train_and_background(start):
    n=16
    net=sim.BrainNetwork(list(map(str,range(n))),np.ones(n),sparse.csr_matrix((n,n)))
    hits=np.zeros((20000,4),np.uint8)
    kernel=sim._run_kernel
    rates=lambda ids,r:{i:r for i in ids}
    extras=[(rates(range(6,10),150 if start==t else 0),(t/10,t/10+2000)) for t in (0,70000)]
    extras.append((rates(range(10,16),150),(7000,9000)))
    def run():
        return sim.simulate(net,10000,rates(range(6),150),(0,2000),seed=12,engine='numba',
                            background_hz=np.r_[np.ones(6)*5,np.zeros(4),np.ones(6)*5],
                            background_weight_mv=2,extra_inputs=extras,late_from_ms=3000)
    ref=run()
    audits=[]
    for shift in (False,True):
        audit=np.zeros((100000,2),np.uint64)
        with patch.object(sim,'_run_kernel',lambda *args:kernel(*args,None,(not shift,shift,start,hits,audit))):
            r=run()
        audits.append(audit)
        np.testing.assert_array_equal(ref.spike_counts,r.spike_counts)
        if not shift:
            np.testing.assert_array_equal(ref.spikes_per_bin,r.spikes_per_bin)
        else:
            np.testing.assert_array_equal(r.late_counts[6:10],ref.spike_counts[6:10])
    assert hits.sum()>0 and ref.spike_counts[6:10].min()>0
    np.testing.assert_array_equal(*audits)


def test_gap_difference_tracks_original_slot():
    v=np.zeros((6,2,2,2))
    v[:,0,0,1]=3
    v[:,1,1,1]=3
    r=contrasts(v)
    assert r['gap']['mean']==0
    assert r['first_vs_second_gap']['mean']==3
    assert r['first_vs_second_gap']['both']==6


@pytest.mark.parametrize('start,active',[(0,range(4)),(70000,range(4,10))])
def test_ten_slot_replay_preserves_inactive_slots(start,active):
    n=22
    net=sim.BrainNetwork(list(map(str,range(n))),np.ones(n),sparse.csr_matrix((n,n)))
    hits=np.zeros((20000,10),np.uint8)
    kernel=sim._run_kernel
    extras=[({6+i:150. if start==t and i in active else 0. for i in range(10)},
             (t/10,t/10+2000)) for t in (0,70000)]
    extras.append((dict.fromkeys(range(16,22),150.),(7000,9000)))
    audits=[]
    for shift,target in ((False,start),(True,start),(True,35000)):
        audit=np.zeros((100000,2),np.uint64)
        def observe(*args):
            kernel(*args,None,(not shift,shift,start,hits,audit),target)
        with patch.object(sim,'_run_kernel',observe):
            result=sim.simulate(net,10000,dict.fromkeys(range(6),150.),(0,2000),seed=12,
                engine='numba',background_hz=np.r_[np.ones(6)*5,np.zeros(10),np.ones(6)*5],
                background_weight_mv=2,extra_inputs=extras,late_from_ms=3000)
        if not shift:
            ref=result
        else:
            np.testing.assert_array_equal(ref.spike_counts,result.spike_counts)
            np.testing.assert_array_equal(audit,audits[0])
            if target==start:
                np.testing.assert_array_equal(ref.spikes_per_bin,result.spikes_per_bin)
            else:
                np.testing.assert_array_equal(result.late_counts[6:16],ref.spike_counts[6:16])
        audits.append(audit)
    np.testing.assert_array_equal(np.flatnonzero(hits.sum(0)),list(active))
