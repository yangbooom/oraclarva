import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from longitudinal_phases import measure
from longitudinal_restart import restart


def trial(end):
    x=np.zeros((20000,53))
    y=np.zeros((20000,7),dtype=np.uint8)
    for i in range(5):
        x[end-i*400,39+i]=1
    return x,y


def test_first_cast_excluded_and_complement():
    x,_=trial(2000)
    x[:,0:39:3]=np.arange(20000)[:,None]*1e-6
    x[2000,51]=1
    r=measure(x,2000)
    assert r['complete_before']==0 and r['waves']==1
    np.testing.assert_allclose([r['early'],r['late'],r['during']],[1999,18000,1601])


def test_reinitiation_window_and_delay():
    x,y=trial(14999)
    y[14999+4430:14999+4432,1]=1
    assert restart(x,y)['arrivals']==[5000]
    assert restart(x,y)['status']=='missing'
    y[-1,2]=1
    assert restart(x,y)['status']=='restart'
    assert restart(*trial(15000))['status']=='censored'


def test_gate_lesion_preserves_time_constant_and_targets():
    from pair_gate_lesion import cut
    import pytest
    text='a\nb\nc\nd\n3 2.0 4e-09\n13 14 15 16 17 18\n'
    assert cut(text)==text.replace('4e-09','0')
    with pytest.raises(ValueError):
        cut(cut(text))


def test_conductance_reduces_extreme_inhibition():
    from a5_conductance import compare
    currents=np.zeros((500,5))
    currents[:,4]=-4
    change,low=compare(currents,np.zeros(500))
    assert (change==-1).all() and low[0]<-400
    assert (low[1:]>np.tile([-70,-75,-80],2)).all()


def test_shared_and_separate_relay_topologies():
    from shared_pair_touch import transform
    import pytest
    src='synapse 2 3 1.8e-09 excitatory 0\n'+''.join(
        f'synapse {i} {j} 4e-09 inhibitory 0\n' for i in (3,43) for j in range(13 if i==3 else 17,19))
    shared=transform(src,True)
    assert 'synapse 2 43 ' in shared and 'synapse 2 3 ' not in shared
    split=transform(src,False)
    assert 'synapse 2 3 ' in split and 'synapse 3 16 ' not in split and 'synapse 3 17 ' in split
    with pytest.raises(ValueError):
        transform(shared,False)


def test_clock_requires_same_presynaptic_drive():
    from shared_pair_clock import clock
    import pytest
    axial='synapse 2 3 1.8e-09 excitatory 0\nsynapse 2 25 1.8e-09 excitatory 0\n'
    bridge='a\nb\nc\nd\n3 2.0 4e-09\n'
    assert clock(bridge,axial)==bridge.replace('3 2.0','25 2.0')
    with pytest.raises(ValueError):
        clock(bridge,axial+'synapse 4 25 1e-09 excitatory 0\n')


def test_preserved_clock_disables_only_persistent_current():
    from shared_pair_clock import clock
    src='synapse 2 3 1.8e-09 excitatory 0\nsynapse 2 25 1.8e-09 excitatory 0\n'
    b=clock('a\nb\nc\nd\n3 2.0 4e-09\n13 14 15 16 17 18\n',src)
    assert b.splitlines()[4]=='25 2.0 4e-09'


def test_shared_crawl_keeps_two_contraction_bands():
    from score_shared_crawl import summarize,d
    import pytest
    rows=[dict(seed=s,full_motion=dict(signed_speed_um_s=10),all_cycles=dict(
        cycles=10,stride_um=140 if s else 139.999,period_s=3.75,
        contraction_percent={k:40.99 if s==1 else 41. for k in d.crawl.SEGS})) for s in range(6)]
    a=summarize(rows)
    assert a['stride_ok']==a['pilot_ok']==5
    assert a['final_range_ok']==a['period_ok']==6
    with pytest.raises(ValueError):
        summarize(rows[:-1]+rows[:1])
