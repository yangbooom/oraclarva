import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_hold_force import measures


def test_paired_asymmetry_and_units():
    a=np.zeros((10,37))
    b=a.copy()
    a[:,0]=1e-12
    a[2,8]=1
    a[3:,16]=2000
    b[3:,16:18]=500
    a[:,18]=699
    a[:5,30]=1000
    r=measures(a,b)
    assert r['force_nNs'][0]==14 and r['local']
    assert r['force_nNs_first']==[3,0,None,None]
    assert r['current_pAs'][0]==pytest.approx(.01)
    assert r['motor_events'][0]==1 and r['base_gate'][0]==.5
    a[:,18]=700
    assert not measures(a,b)['local']


def test_invalid_force_and_no_effect():
    a=np.zeros((3,37))
    assert not measures(a,a)['local']
    with pytest.raises(ValueError):
        measures(a,a[:-1])
    a[0,0]=np.nan
    with pytest.raises(ValueError):
        measures(a,a)


def test_first_strict_excitation_release():
    from hold_saturation import first_decay
    assert first_decay(1500,np.exp(-.004))==1829
    assert first_decay(4,.5)==3
    with pytest.raises(ValueError):
        first_decay(1,1)
