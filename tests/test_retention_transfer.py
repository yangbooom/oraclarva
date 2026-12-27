import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_transfer import score,measure


def test_transfer_controls_sugar_and_tests_same_seeds():
    x=np.zeros((6,2,2,2,2,2,2,4))
    x[:,:,:,0]+=8
    x[:,:,:,:,0]+=20
    x[:,:,:,0,0,:,0,:2]+=[1,-1]
    x[:,:,:,1,0,:,1,:2]+=[3,-2]
    assert score(x)['both']==6
    x[0,:,:,1,0,:,1,0]-=3
    x[1,:,:,1,0,:,1,1]+=2
    assert score(x)['supported']==[True,False]
    with pytest.raises(ValueError):
        score(x[:-1])


def test_value_is_group_mean_difference():
    x=np.zeros((2,55),dtype=np.int64)
    x[:,7:10]=[1,3,5]
    np.testing.assert_array_equal(measure(x,[0,1],[2]),[-6,0,0,0])


def test_bilateral_mean_preserves_each_tick_and_ignores_side_order():
    from retention_transfer import bilateral_mean
    x=np.array([[0.,1.],[0.5,0.1],[1.,1.]])
    orig=x.copy()
    y=bilateral_mean(x)
    np.testing.assert_array_equal(x,orig)
    np.testing.assert_array_equal(y,bilateral_mean(x[:,::-1]))
    np.testing.assert_array_equal(y[:,0],y[:,1])
    np.testing.assert_array_equal(y.sum(1),x.sum(1))
    for bad in (np.array([[np.nan,0]]),np.array([[-.1,.7]]),x[:,0]):
        with pytest.raises(ValueError):
            bilateral_mean(bad)


def test_donor_cross_uses_test_odor_axis():
    from retention_transfer import donors
    a=np.zeros((6,2,2,2,2,2,2,4))
    b=np.ones_like(a)
    a[...,1,:]=1
    b[...,1,:]=0
    first,second=donors(a,b)
    np.testing.assert_array_equal(first,0)
    np.testing.assert_array_equal(second,1)
    np.testing.assert_array_equal(a+b,first+second)


def test_agreement_checks_identity_not_only_fraction():
    from compare_retention_controls import agreement
    x=np.zeros((6,2,2,2,2,2,2,4))
    x[:3,:,:,0,0,:,0,:2]=[2,-2]
    y=np.roll(x,3,axis=0)
    result=agreement(x,y)
    assert result['both']==[0,0] and result['gained']==result['lost']==[3,0]
