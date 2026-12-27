import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_motor_overlap import force_components,measure


def test_signed_tendon_groups_cancel_before_absolute_value():
    force=np.zeros((1000,46))
    force[:,0]=3
    force[:,24]=2
    mask=np.zeros(46,bool)
    mask[[0,23]]=True
    assert force_components(force,mask)==[1.,3.,2.]
    mask[0]=False
    with pytest.raises(ValueError):
        force_components(force,mask)


def test_keep_unmapped_neurons_out_of_output_count():
    probe=np.zeros((2200,70))
    probe[150,12:22]=1
    probe[:,24:]=1
    mask=np.tile(np.arange(23)<6,2)
    active=np.arange(12)<10
    r=measure(probe,150,active,mask)
    assert r['all'] and r['count']==10 and not r['current']
    assert r['share']==pytest.approx(12/46)
    probe[50,11]=1
    assert measure(probe,150,active,mask)['current']
    with pytest.raises(ValueError):
        measure(probe,201,active,mask)


def test_passive_balance_is_not_a_share_of_actuation():
    from score_yaw7 import metrics
    x=np.zeros((2500,8))
    x[:,0]=3
    x[:,1]=-1
    x[:,4]=2
    x[:,5]=-2
    assert metrics(x)['share']==.75
    assert metrics(x)['residual']==0
    with pytest.raises(ValueError):
        metrics(x[:-1])
