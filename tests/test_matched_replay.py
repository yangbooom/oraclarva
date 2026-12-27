import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_matched_replay import counts,panel,contrast


def test_weighting_and_delay():
    x=np.zeros((20000,2,9),dtype=np.int64)
    x[1,0]=[3,1,0,0,1,1,0,4,3]
    assert counts(contrast(x),-1).tolist()==[0,1,-2,0,0,1,-1]
    x[0,0,0]=1
    with pytest.raises(ValueError):
        contrast(x)


def test_joint_seed_and_no_pseudoreplication():
    y=np.zeros((6,2,2,2,7),dtype=np.int64)
    y[:5,:,:,:,0]=48
    y[1:,:,:,:,1]=-1
    assert panel(y)['n']==4 and not panel(y)['supported']
    y[0,:,:,:,1]=-1
    assert panel(y)['supported'] and panel(y)['rates']['valence'][0]==.05
    with pytest.raises(ValueError):
        panel(y[:5])


def test_exchange_orients_both_backgrounds():
    from score_matched_k1 import effects
    x=np.zeros((20000,2,9),dtype=np.int64)
    y=x.copy()
    x[2,0,7]=4
    y[2,1,7]=3
    assert effects(x,y)[2,:,7].tolist()==[4,3]
    with pytest.raises(ValueError):
        effects(x,y[:-1])


def test_swap_only_specified_synapses():
    from matched_k1 import swap
    from dataclasses import dataclass
    from scipy.sparse import csr_matrix
    @dataclass
    class Net:
        weights:csr_matrix
    a=Net(csr_matrix(np.ones((4,4))))
    b=Net(csr_matrix((4,4)))
    c=swap(a,b,np.array([1,2]),np.array([0,3]))
    assert c.weights.nnz==12 and a.weights.nnz==16 and b.weights.nnz==0
    assert c.weights[1,0]==0 and c.weights[2,3]==0 and c.weights[2,2]==1


def test_first_cast_includes_event_and_censored_trials():
    from matched_first_cast import timing
    x=np.zeros((5,2,9),dtype=np.int64)
    assert timing(x,x)['first'] is None
    x[2,0,5]=1
    blank=x.copy()
    x[3,0,7]=1
    r=timing(x,blank)
    assert r['first_diff'] and r['blank_equal'] and r['net']['mbon']==3
    blank[2,0,5]=0
    assert not timing(x,blank)['blank_equal']


def test_longitudinal_excludes_first_cast_and_subtracts_blank():
    from score_matched_longitudinal import prefix,ARMS
    traces={a:np.zeros((20000,53)) for a in ARMS}
    blank=np.zeros((20000,2,9))
    traces['A+'][4,51]=1
    traces['B+'][4,46]=1
    traces['omit'][1,50]=blank[1,1,4]=1
    assert prefix(traces,blank)['first_change'] is None
    traces['B+'][3,49]=1
    assert prefix(traces,blank)['drive']==3


def test_antennal_exchange_requires_dominance_within_seed():
    from score_matched_swap import decompose
    x = np.full((6, 2, 2, 2, 2), 20)
    y = x.copy()
    y[:5, ..., 0] *= -1
    y[:4, ..., 1] *= -1
    y[4, ..., 1] = 0
    result = decompose(x, y)
    assert result["dominant"] == [5, 4]
    assert result["supported"] == [True, False]
    assert result["odd"][4] == [1, .5]
    assert result["even"][4] == [0, .5]
    with pytest.raises(ValueError):
        decompose(x[:5], y)


def test_bend_flip_excludes_ties_and_censoring():
    from score_steering_bend import summarize, GROUPS, ORDERS
    rows = [dict(seed=s, order=o, arm=a, sign=k, original=int(s != 5),
                 swapped=-1 if s < 4 or k == 1 else 0)
            for s in range(6) for o in ORDERS for a in GROUPS for k in (-1, 1)]
    score = summarize(rows)
    assert not score["supported"]
    assert score["seeds"][4]["flips"] == score["seeds"][4]["lost"] == 4
    assert not score["seeds"][5]["majority"]
    with pytest.raises(ValueError):
        summarize(rows[:-1])
