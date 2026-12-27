import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from native_memory_panel import checked


def test_reject_missing_or_duplicate_and_cancelling_off():
    rows = [dict(group=g, odor=o, sign=s, displacement_y_um=1.)
            for g in ("A+", "B+") for o in ("A", "B") for s in (-1, 1)]
    assert checked(rows, "learning_off")["reciprocal_um"] == 0
    with pytest.raises(ValueError):
        checked(rows + rows[:1], "paired")
    with pytest.raises(ValueError):
        checked(rows[:-1], "paired")
    rows[0]["displacement_y_um"] = rows[1]["displacement_y_um"] = 2.
    with pytest.raises(ValueError):
        checked(rows, "learning_off")


def test_detects_channel_reordering_or_graph_substitution():
    from native_memory_panel import check_inputs
    rows = [dict(group=g, odor=o, sign=s, graph=g, channels=o)
            for g in ("A+", "B+") for o in ("A", "B") for s in (-1, 1)]
    assert check_inputs(rows) == {"A":"A", "B":"B"}
    for field in ("graph", "channels"):
        with pytest.raises(ValueError):
            check_inputs(rows[:-1]+[{**rows[-1], field:"different"}])


def test_specificity_requires_intact_success_and_all_shuffle_failures():
    from native_memory_panel import specific
    all_fail = {arm: {"passed": False} for arm in ("intact", "shuffle1", "shuffle2", "shuffle3")}
    assert not specific(all_fail)
    all_fail["intact"]["passed"] = True
    assert specific(all_fail)
    all_fail["shuffle2"]["passed"] = True
    assert not specific(all_fail)
    del all_fail["shuffle2"]
    with pytest.raises(ValueError):
        specific(all_fail)


def test_indexed_trace_timing_is_channel_specific():
    import numpy as np
    from audit_indexed_memory import timing
    a = np.zeros((20000,46))
    b = a.copy()
    assert timing(a,b)==dict(position=None,wave=None,cast=None)
    b[0,44] = 1
    b[3,38] = 1e-12
    b[7,45] = 1
    assert timing(a,b)==dict(position=3,wave=0,cast=7)
    with pytest.raises(ValueError):
        timing(a[:-1],b)


def test_fixed_order_cancels_sequence_only_and_reverses_unpaired():
    from cross_indexed_order import contrasts
    def data(a,b):
        return {(g,o,k): (a if g=='A+' else b)*k*(1 if o=='A' else -1)
                for g in ('A+','B+') for o in 'AB' for k in (-1,1)}
    r = contrasts(data(3,1),data(1,3),data(3,1))
    assert r['AB']==r['BA']==r['balanced']==r['second_gap']==0
    assert r['second']==-4
    r = contrasts(data(3,1),data(3,1),data(1,1))
    assert r['AB']==r['BA']==r['balanced']==4


@pytest.mark.parametrize("second,group,first_id,last_id,reward", [
    (False,"A+",1,2,(0.,2000.)),(False,"B+",2,1,(0.,2000.)),
    (True,"A+",2,1,(7000.,9000.)),(True,"B+",1,2,(7000.,9000.))])
def test_training_slots(monkeypatch,second,group,first_id,last_id,reward):
    from types import SimpleNamespace
    import numpy as np
    from scipy.sparse import csr_matrix
    import track_d_controls as d
    net = SimpleNamespace(contacts=csr_matrix((5,5)),weights=csr_matrix((5,5)))
    state = {key:np.array([i]) for i,key in enumerate(('kc','odor_a','odor_b','dan','mbon'))}
    state['sugar']=np.array([0])
    calls = []
    monkeypatch.setattr(d,'Plasticity',lambda *a,**k:SimpleNamespace(attach=lambda n:n,bake=lambda n:n))
    monkeypatch.setattr(d.cond,'simulate',lambda *a,**k:calls.append((a,k)))
    d.train_memory(net,SimpleNamespace(background_hz=1,background_mv=2),state,3,group,'paired',second=second)
    assert len(calls)==3
    for cycle,(args,kwargs) in enumerate(calls):
        assert args[1:]==(10000.,{first_id:150.},(0.,2000.))
        assert kwargs['extra_inputs']==(({0:150.},reward),({last_id:150.},(7000.,9000.)))
        assert kwargs['seed']==300+cycle
