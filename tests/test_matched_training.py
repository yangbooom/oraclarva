"""Verify compiled stimulus sampling with disconnected reward cells."""
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from track_d_controls import paired_sugar_windows
from oraclarva.brain_sim import BrainNetwork,simulate


def test_common_draws_outside_isolated_reward_cells():
    n=24
    net=BrainNetwork(list(map(str,range(n))),np.ones(n),csr_matrix((n,n)))
    first={0:150.,1:150.}
    last=({2:150.,3:150.},(7000.,9000.))
    outputs=[]
    for matched in (False,True):
        counts=[]
        for second in (False,True):
            windows=paired_sugar_windows([4,5,6,7],second)
            reward=windows if matched else (windows[int(second)],)
            y=simulate(net,10000.,first,(0.,2000.),extra_inputs=(*reward,last),seed=51,
                       background_hz=40.,background_weight_mv=68.75,engine='numba')
            counts.append(y.spike_counts)
        outputs.append(counts)
    other=np.r_[0:4,8:n]
    assert np.any(outputs[0][0][other]!=outputs[0][1][other])
    np.testing.assert_array_equal(outputs[1][0][other],outputs[1][1][other])


def test_omission_and_reciprocal_signs():
    import pytest
    from matched_movement import assess
    rows=[dict(seed=s,order=o,arm=g,sign=k,metrics={'center':s*10+k*v})
          for s in range(6) for o in ('AB','BA') for g,v in [('B+',2),('A+',-1),('omit',1)]
          for k in (-1,1)]
    report=assess(rows)
    np.testing.assert_array_equal(report['reciprocal_B'],np.full((6,2),6))
    np.testing.assert_array_equal(report['reward_vs_blank'],np.full((6,2),2))
    with pytest.raises(ValueError):
        assess(rows[:-1]+[rows[0]])


def test_signed_averages_do_not_count_ties_or_double_count_orders():
    from verify_matched_movement import paired,stats
    import pytest
    y={(s,o,g,k):s*10+k*({'omit':2,'A+':1,'B+':3}[g] if s else 0)
       for s in range(6) for o in ('AB','BA') for g in ('A+','B+','omit') for k in (-1,1)}
    m=paired(y)
    assert stats(m['reward_vs_blank'])['positive']==5
    assert stats(m['reciprocal_B'])['supported']
    y.pop((5,'BA','omit',-1))
    with pytest.raises(ValueError):
        paired(y)


def test_length_and_heading_contributions():
    from matched_propulsion import difference
    def row(length,alignment):
        return dict(length=length,alignment=alignment,net=length*alignment,
                    side=0.,back=0.,center=length*alignment)
    d=difference(row(3.,-.5),row(1.,.5))
    assert d['size']==0 and d['angle']==-2.
    d=difference(row(3.,.5),row(1.,.5))
    assert d['size']==1. and d['angle']==0.
