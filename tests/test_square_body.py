from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_square_body import measure,contrast
from score_dan_voltage import classify


def test_posterior_reference():
    a=np.zeros((11000,46))
    a[:,1:39:3]=np.arange(13)[::-1]*1e-4
    a[1000:,1:39:3]+=2e-6
    a[3000:,1:39:3]+=3e-6
    a[3000:,0:39:3]+=9e-6
    np.testing.assert_allclose(measure(a),[5,2,3,0,0],atol=1e-9)
    with pytest.raises(ValueError):
        measure(a[:-1])


def test_matched_contrast():
    x=np.zeros((2,6,2,2,2,3,1))
    x[...,0,0,0]=2
    x[...,1,1,0]=3
    x[...,0,:,0]+=5
    np.testing.assert_array_equal(contrast(x)[0,0,:,:,0],[[2,3],[-2,-3]])


def test_gate_count_boundary():
    x=np.zeros((20,4))
    for n,peak,expected in [(0,0,0),(8,7,1),(9,8,2),(9,8.1,3)]:
        x[:n,1]=22
        x[-1,3]=peak
        assert classify(x)[0]==expected


def test_delivery_compares_absolute_ticks():
    from score_square_descending import differences
    a=np.zeros((20,7))
    b=a.copy()
    b[1,1]=1
    b[2,3]=1
    b[2,5]=1
    b[10,6]=1
    assert differences(a,b)==[1,20,2,20,2,10]


def test_a5_replay_input_and_inhibition():
    from square_a5 import replay,transfer
    e=np.zeros((900,44),np.uint8)
    e[100,9]=1
    e[:,17]=replay(e)
    np.testing.assert_array_equal(np.flatnonzero(e[:,17]),[672])
    other=e.copy()
    other[[624,632],43]=1
    other[:,17]=replay(other)
    assert not other[672,17]
    assert transfer(e,other,43,673)
    assert transfer(other,e,43,673)
    assert not transfer(other,e,9,673)


def test_wall_requires_bilateral_input_and_gate():
    from score_square_wall import sensor
    w=np.zeros((100,8))
    w[:,1]=1
    gate=np.ones(100)
    assert not sensor(w,gate).any()
    w[:,2]=1
    assert not sensor(w,gate*0).any()
    np.testing.assert_array_equal(np.flatnonzero(sensor(w,gate)),[0])


def test_wall_latency_uses_pre_step_pose():
    from square_wall_latency import latency
    e=np.zeros((4100,44))
    e[1000,18]=1
    e[1374,9]=1
    length=np.full(len(e),120.)
    length[1374:]=110.
    r=latency(e,np.zeros((len(e),8)),length)
    assert r==[[374,-1,-1,375,0,-1,0,0]]


def test_three_factor_allocation():
    from square_wall_factors import allocate
    panel=np.zeros((8,2))
    panel[7,0]=3
    panel[1::2,1]=2
    np.testing.assert_allclose(allocate(panel),[[1,2],[1,0],[1,0]])


def test_common_direction_includes_key_omission():
    from score_square_keys import assess
    x=np.zeros((2,6,2,2,2,3,6,3))
    for m in range(2):
        for b in range(2):
            x[0,:,:,m,b,b,:,:]=1-2*m
    assert assess(x)[3].all()
    x[...,1:,0]=0
    np.testing.assert_array_equal(assess(x)[3],[False,True,True])


def test_independent_timing_difference():
    from check_square_cut import reciprocal
    panel=np.random.default_rng(9).normal(size=(2,6,2,2,2,3,5))
    c=contrast(panel)
    np.testing.assert_allclose(reciprocal(panel),c[0]-c[1],atol=1e-12)


def test_cancellation_is_distinct_from_consistency():
    from square_cancellation import ratio,stable
    x=np.ones((2,6,2,2,6,2))
    x[...,1]=-1
    np.testing.assert_array_equal(ratio(x),[0,0])
    np.testing.assert_array_equal(stable(x)[1],[True,False])
    np.testing.assert_array_equal(stable(-x)[1],[False,True])
    x[...,1:,0]=0
    assert not stable(x)[1].any()


def test_reciprocal_paths_include_interaction():
    from n1_paths import split
    net,path=split(np.array([[10.,6.],[1.,3.]]))
    assert net==6 and path==1
    with pytest.raises(ValueError):
        split(np.array([[0.,1.],[1.,np.nan]]))


def test_n1_control_changes_only_output_rows():
    from n1_sign import change
    from scipy.sparse import csr_matrix
    graph=csr_matrix([[0,1,2],[-2,0,-4],[1,0,0]])
    for sign in (1,-1,0):
        expected=graph.toarray()
        expected[:2]=sign*abs(expected[:2])
        np.testing.assert_array_equal(change(graph,[0,1],sign).toarray(),expected)
    assert graph[1,0]==-2
    with pytest.raises(ValueError):
        change(graph,[0,1],2)


def test_lateral_mirror_removes_common_shift():
    from gradient_lateral import mirrored
    panel=np.ones((6,2,2,2,2,1))
    panel[...,1,:]+=3
    np.testing.assert_array_equal(mirrored(panel)[0,:,:,0],[[3,-3],[-3,3]])


def test_f1_weight_activity_split():
    from f1_budget import parts
    c=np.array([[[3,1]],[[1,2]]])
    w=np.array([[[1],[3]],[[2],[4]]])
    dw,dc=parts(c,w)
    np.testing.assert_allclose(dw[0]-dw[1],c.mean(0)@(w[0]-w[1]))
    np.testing.assert_allclose(dc[0]-dc[1],(c[0]-c[1])@w.mean(0))
