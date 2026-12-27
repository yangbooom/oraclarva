from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from local_replay import build,replay


@pytest.fixture(scope='module')
def exe(tmp_path_factory):
    path=tmp_path_factory.mktemp('local')/'replay'
    build(path)
    return path


def test_delay_then_local_spike_and_inhibition(exe):
    events,peak=replay(exe,3,[(0,0,1400.),(3066,1,1400.),(3066,2,-1400.)],[0],50)
    np.testing.assert_array_equal(events,[[18,0],[36,1]])
    np.testing.assert_allclose(peak,[7.,7.,0.])


def test_refractory_preserves_incoming_current(exe):
    events,peak=replay(exe,1,[(0,0,1400.),(1,0,1400.)],[0,3067],60)
    np.testing.assert_array_equal(events,[[18,0],[41,0]])


def test_impulse_matches_discrete_kernel(exe):
    events,peak=replay(exe,1,[(0,0,.275)],[0],500)
    g=.275
    v=maximum=0.
    for _ in range(482):
        v=.995*v+.005*g
        maximum=max(v,maximum)
        g*=np.exp(-.02)
    assert not len(events)
    assert peak[0]==pytest.approx(maximum,abs=1e-12)


def test_motor_crosswalk_keeps_published_contacts_distinct():
    import json
    from map_dbd_mn4 import build,OUTPUT,SOURCE
    if not SOURCE.exists():
        pytest.skip('requires local snapshot')
    result=build()
    assert result==json.loads(OUTPUT.read_text())
    assert not result['runtime_enabled']
    assert [(r['contacts'],r['axial_id'],r['actuator']) for r in result['pairs']]==[(3,310,3),(2,303,26)]


def test_first_spike_closure():
    from sensory_bound import closure
    # Disconnected strong cycle cannot start itself. Equality is retained.
    edges=[(0,1,7.),(1,2,6.),(3,4,9.),(4,3,9.)]
    active,upper=closure(np.array([0.,0.,1.,0.,0.]),edges,[0])
    assert active.tolist()==[True,True,True,False,False]
    assert upper.tolist()==[0.,7.,7.,0.,0.]


def test_impulse_bound():
    from sensory_bound import impulse_bound
    t=np.arange(10000)
    h=.005*(.995**(t+1)-np.exp(-.02*(t+1)))/(.995-np.exp(-.02))
    bound=impulse_bound()
    assert max(h[i::23].sum() for i in range(23)) <= bound < 1/(1-np.exp(-.46))
    assert bound < impulse_bound(relaxed=True)
    assert sum(h[j:j+23].max() for j in range(0,len(h),23)) <= impulse_bound(relaxed=True)
