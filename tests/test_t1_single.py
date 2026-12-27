import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from t1_single import single
from verify_t1_single import measure


def test_only_t1_is_changed():
    prefix='synapse 152 51 1.8e-09 excitatory 0\n'*2
    edges=[f'synapse 153 {i} 1.8e-09 excitatory 0\n' for i in range(50)]
    original=prefix+''.join(edges+edges[:8])
    assert single(original)==prefix+''.join(edges)
    with pytest.raises(ValueError):
        single(original+edges[0])
    with pytest.raises(ValueError):
        single(original.replace('153 0 1.8','153 0 1.7'))


def test_causal_boundary():
    x=np.zeros((20000,46))
    x[100,39]=1
    y=x.copy()
    y[1819,1]=13e-6
    r=measure(y,x,1719)
    assert r['latency']==1719 and r['peak']==pytest.approx(1)
    y[1818,1]=1e-15
    with pytest.raises(AssertionError):
        measure(y,x,1719)


def test_history_interaction_and_missing_panel():
    from verify_t1_history import split
    r=split(np.array([[0.,4.],[1.,8.]]))
    assert r==dict(history=[4,7],body=[1,4],interaction=3,supported=True)
    assert not split(np.array([[0.,5.],[3.,2.]]))['supported']
    with pytest.raises(ValueError):
        split(np.array([[0.,np.nan],[3.,2.]]))


def test_paired_delivery_order():
    from t1_noise import pack
    dn=np.zeros((20000,2,5),dtype=np.int64)
    dn[12,1]=[1,2,3,4,5]
    x=pack(dn)
    assert x.shape==(2,20000,3)
    assert x[1,12].tolist()==[1,2,5] and not x[0].any()
    dn[0,0,0]=-1
    with pytest.raises(ValueError):
        pack(dn)
