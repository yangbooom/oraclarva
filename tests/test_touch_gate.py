import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_touch_gate import verdict


def test_reduction_is_paired_and_strict():
    x=np.zeros((6,2,2))
    x[:5,0,0]=[-1,1,-20,30,-10]
    x[:,1,1]=0
    assert verdict(x)['support']
    x[5,1,0]=100
    assert not verdict(x)['support']
    x[5,1,0]=0
    x[0,1,0]=1
    assert not verdict(x)['support']
    with pytest.raises(ValueError):
        verdict(x[:5])


def test_only_pdm_is_exchanged_and_only_post_onset_cut():
    from touch_cast_swap import variants
    a=np.ones((2,40000,7))
    a[1,12000:,4]=3
    a[1,12000:,0]=2
    orig,cut,swap=variants(a)
    np.testing.assert_array_equal(orig[:,:,:2],swap[:,:,:2])
    np.testing.assert_array_equal(orig[::-1,:,2],swap[:,:,2])
    np.testing.assert_array_equal(cut[:,:12000],orig[:,:12000])
    assert not cut[:,12000:,2].any()
    a[0,2,0]=.5
    with pytest.raises(ValueError):
        variants(a)
