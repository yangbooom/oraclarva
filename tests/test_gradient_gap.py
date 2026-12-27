import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import numpy as np
import pytest
from gradient_gap import contrast,summary


def test_matched_signs_and_order_average():
    x=np.zeros((2,6,2,2,2,2))
    x[0,0,0,0,0,1]=4
    x[0,1,1,0,1,1]=8
    x[1,2,0,1,1,0]=6
    x[1,3,1,0,1,0]=10
    expected=np.zeros((2,6,2))
    expected[0,0,0],expected[0,1,1],expected[1,2,1],expected[1,3,1]=2,-4,3,-5
    np.testing.assert_array_equal(contrast(x),expected)
    np.testing.assert_array_equal(contrast(x+100),expected)
    np.testing.assert_array_equal(contrast(x[...,::-1]),-expected)
    with pytest.raises(ValueError):
        contrast(x[:,:5])
    x.flat[0]=np.nan
    with pytest.raises(ValueError):
        contrast(x)


def test_requires_joint_seeds_and_positive_means():
    v=np.ones((2,6,2))
    v[0,0,0]=0
    assert summary(v)['supported']
    v[1,1,1]=0
    assert not summary(v)['supported']
    v[1,1,1]=1
    v[0,0,0]=-5
    assert not summary(v)['supported']


def test_permutations_keep_four_cells_together():
    from gradient_transfer import compare
    y=np.arange(24.).reshape(2,6,2)
    x=np.zeros((6,2,2,3))
    x[...,1]=-y.transpose(1,0,2)
    score,count=compare(x,y)
    np.testing.assert_allclose(score,[0,1,0])
    np.testing.assert_array_equal(count,[720,1,720])


def test_temporal_precedence_includes_censoring():
    from gradient_order import classify
    assert classify([20,12,11,12])==['before','same']
    assert classify([20,12,13,20000])==['after','none']
    assert classify([20000,20000,0,20000])==['before','none']


def test_silent_voltage_margin_excludes_unchanged_cells():
    from silent_replay import parse
    assert parse(b'0 0 0 0 1000 2 0')['margin'] is None
    sample=parse(b'3 50 0 0.2 0.03 6 0 43 3 2 4')
    assert sample['margin']==.03 and sample['cells']=={43:3,2:4}
    with pytest.raises(ValueError):
        parse(b'3 50 0 0.2 -0.03 6 0')


def test_silent_arrival_window_preserves_missing_events():
    from silent_replay import parse
    sample=parse(b'1 1 0 0.4 0.5 1 0 43 2 | 100 148 19732 -1')
    assert sample['timing']==[(100,148),(19732,-1)]
    with pytest.raises(ValueError):
        parse(b'1 1 0 0.4 0.5 1 0 | 100')


def test_keystone_order_and_censored_headings():
    from keystone_score import score
    keys=np.array([(s,i,g+1,0,4,k) for s,i,g,k in np.ndindex(6,2,4,2)])
    angles=np.zeros((96,5000))
    times=np.full(96,-1)
    angles[0,4999]=-30
    times[0]=4999
    assert score(keys,angles,times).tolist()==[[1,0]]+[[0,0]]*5
    keys[1]=keys[0]
    with pytest.raises(ValueError):
        score(keys,angles,times)
