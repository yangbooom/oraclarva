import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from boundary_touch import extend, A08, PAIR, BrainNetwork
from boundary_loop import isolate
from score_boundary_loop import a5_voltage


def test_probe_edges_and_cut():
    n = 3066
    net = BrainNetwork(list(map(str,range(n))), -np.ones(n), sparse.eye(n,format="csr"))
    ctx = SimpleNamespace(network=lambda _:net, scale=np.ones(n), fit=SimpleNamespace(W_BASE=.275))
    edges = [dict(pre=a,post=b,contacts_by_confidence=[count])
             for a,row in zip(A08,((1,2),(2,6))) for b,count in zip(PAIR,row)]
    edges.append(dict(pre="1",post=PAIR[1],contacts_by_confidence=[1,2]))
    w = extend(ctx, 0, edges).weights
    assert w[n:,:n].nnz == 0 and w[n:,n+4:].nnz == 0
    assert w[1,n+3] == w[1,n+5] == -.275*3
    assert (w[:n,:n] != net.weights).nnz == 0


def test_no_duplicate_short_relay():
    source = "synapse 2 3 1.8e-09 excitatory 0\n"
    assert isolate(source) == ""
    with pytest.raises(ValueError):
        isolate(source+"synapse 2 43 1.8e-09 excitatory 0\n")


def test_boundary_arrives_after_one_tick():
    events = np.zeros((10, 44))
    b = np.zeros((10, 6, 2))
    b[1,2:4,0] = 1
    v = a5_voltage(events, b)
    assert v[1] == 0 and v[2] == pytest.approx(-40*np.exp(-.1))
    events[1,25] = 1
    assert a5_voltage(events,b)[2] == pytest.approx(v[2]-20*np.exp(-.0005))


def test_sign_contrast_preserves_window_edge():
    from score_boundary_signs import contrast
    x = np.zeros((15000,2,6,2))
    x[499,0,[2,4],0] = 1
    x[500,1,[3,5],0] = 1
    np.testing.assert_array_equal(contrast(x), [1,-1])
    x[200,0,0,0] = 1
    with pytest.raises(ValueError):
        contrast(x)


def test_pair_conductance_reversal_and_decay():
    y = np.zeros((200, 44))
    b = np.zeros((200, 6, 2))
    b[:20, 2:4, 0] = 1
    v = a5_voltage(y, b, conductance=True)
    assert v[0] == 0
    assert v[1] == pytest.approx(-40*np.exp(-.1)/(1+4*np.exp(-.1)))
    assert -10 < v.min() < -9 and v[-1] > -0.1


def test_odor_boundary_unsigned_counts_and_seed_pairing():
    from score_learned_boundary import measure, summarize
    e = np.zeros((20000,2,9), dtype=np.int64)
    b = np.zeros((20000,2,6), dtype=np.uint8)
    e[1,0,7] = 16
    b[1,1,2:6] = 1
    assert measure(e,b).tolist() == [48,0,-2,-2,0]
    panel = np.zeros((6,2,2,2,5), dtype=np.int64)
    panel[:5,...,0] = 48
    panel[1:,...,2] = -1
    panel[:5,...,3] = -1
    result = summarize(panel)
    assert result["pair"] == dict(joint=4,supported=False)
    assert result["signed_pair"] == dict(joint=5,supported=True)
    assert result["hz"][0][0] == .05


def test_conductance_fixed_with_reversal_and_conditional_resets():
    from boundary_convergence import updates, crossings
    a, b = updates(0., 4., -75, 0)
    c, d = updates(0., 4., -70, 0)
    assert a == c == pytest.approx(np.exp(-2.05))
    assert b == pytest.approx(2*d)
    assert updates(0., 4., -75, 1)[1] == pytest.approx(-20/3)
    spikes = np.array([0,1,0,0,0,1,0,0,0])
    assert crossings(np.zeros(9),np.full(9,16.),spikes) == [[0,"early"],[4,"early"],[8,"early"]]
    assert crossings(np.zeros(9),np.zeros(9),spikes) == [[1,"miss"],[5,"miss"]]


def test_boundary_crawl_with_no_cycles_is_a_failed_panel():
    from score_boundary_crawl import report
    rows = [dict(seed=i, all_cycles=None, rejection_reasons={"order": 3}) for i in range(6)]
    result = report(rows)
    assert not result["pilot"] and result["no_cycles"] == list(range(6))
    with pytest.raises(ValueError):
        report(rows[:-1])


def test_boundary_movement_uses_centroid_and_guardrails():
    from verify_boundary_movement import verify_trace
    x = np.zeros((20000,46))
    x[:,36] = 1e-3
    x[-1,1] = 13e-6
    assert verify_trace(x,-.074) == pytest.approx(1.)
    with pytest.raises(ValueError):
        verify_trace(x,-.076)
    x[0,39] = 2
    with pytest.raises(ValueError):
        verify_trace(x,-.074)


def test_long_gaps_exclude_both_incomplete_edges():
    from boundary_progress import partition
    xy = np.column_stack((np.arange(12000),np.zeros(12000)))
    r = partition(xy,np.zeros(12000),np.array([20,6140,12270]))
    assert r["short"]["um"] == 612
    assert r["long"]["um"] == 613
    assert r["edges"]["um"] == 11999-1225
    assert r["long_gaps"] == 1 and r["speed"] == 100


def test_choice_components_with_common_offset():
    from boundary_choice import compare, ARMS, ORDERS
    a = {(s,o,g,k):dict.fromkeys(("center","forward","backward","lateral","head","tail","first","last","waves","cast"),0.)
         for s in range(6) for o in ORDERS for g in ARMS for k in (-1,1)}
    b = {k:dict(r, center=3.,forward=2.,lateral=1.) for k,r in a.items()}
    for (s,o,g,k),r in b.items():
        if g == "B+":
            r["center"] += k
            r["forward"] += k
    result = compare(a,b)
    for key in ("reciprocal_B","reward_vs_blank"):
        assert result["center"][key]["change"]["seed"] == [2.]*6
        assert not result["lateral"][key]["change"]["supported"]
