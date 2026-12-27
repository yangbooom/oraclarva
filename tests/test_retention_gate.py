import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_gate import aggregate


def test_strict_gate_and_projection():
    peak=np.array([[8.,10.,7.],[9.,0.,0.]])
    count=np.array([[0,2,0],[3,0,0]])
    assert aggregate(peak,count,np.array([True,False,True]))==[9.,3,1]
    assert aggregate(peak[:1],count[:1],np.array([True,False,True]))==[8.,0,0]
    with pytest.raises(ValueError):
        aggregate(peak,np.zeros_like(count),np.ones(3,bool))


def test_gate_coincidence_uses_connected_active_kc_only():
    from oraclarva.brain_kernel import record_gate
    probe=np.zeros((3,2))
    connected=np.eye(2,dtype=bool)
    record_gate.py_func(probe,connected,np.array([9.,8.]),np.array([0.,1.]),8.)
    record_gate.py_func(probe,connected,np.array([4.,10.]),np.array([1.,1e-12]),8.)
    np.testing.assert_array_equal(probe,[[9,10],[1,1],[4,8]])


def test_background_ties_do_not_open_gate():
    from score_retention_gate import separation
    x=np.full((6,2,2,3),6.)
    x[:5,:,:,0]=7.
    x[:4,:,:,1]=7.
    x[4,0,1,1]=6.1
    r=separation(x)
    assert r['floor']==6 and r['both']==5
    x[0,0,0,2]=6.1
    assert separation(x)['both']==4


def test_compiled_probe_zero_ticks():
    from oraclarva.brain_kernel import run_kernel
    f=np.zeros(1)
    i=np.zeros(1,dtype=np.int64)
    m=np.ones((1,1))
    args=(0,0,1,1,.9,.1,0.,1.,np.zeros(2,dtype=np.int64),i,f,
          i,f,f,i,i,f,0.,0,1,True,i,i,i,m,m,.1,8.,.9,.9,True,
          f,f,i.astype(np.int32),m,i,f,f,i,i,i)
    probe=np.zeros((3,1))
    run_kernel(*args,gate_probe=(probe,m.astype(bool)))
    assert not probe.any()
    with pytest.raises(ValueError,match='gate probe'):
        run_kernel(*args,gate_probe=(probe[:2],m.astype(bool)))


def test_order_coverage_and_matched_gate_openings():
    from score_retention_gate import separation,paired
    x=np.zeros((6,2,2,3))
    x[:,0,0,0]=9
    x[:,0,1,1]=9
    assert separation(x)['same_graph']==0
    data=np.zeros((6,2,2,3,3,14))
    data[2,0,0,1,1,5]=8.1
    data[2,0,1,1,1,5]=8
    data[2,0,1,2,1,2]=10
    assert paired(data)['flips']==[0,1,1]
