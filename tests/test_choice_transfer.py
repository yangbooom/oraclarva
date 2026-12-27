import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from choice_transfer import measure, first


def test_negative_x_start_and_mirror():
    x=np.zeros((20000,46))
    x[:,:39:3]=np.arange(13)*1e-4
    assert first([0.,-30.,35.])==(1,-1)
    assert measure(x,1,1e-5)[:6]==(-1,0,-1,0,-1,-1)
    for sign in (-1,1):
        x[100:,1]=sign*2e-4
        assert measure(x,sign,1e-5)[:6]==(100,sign,-1,0,-1,101)


def test_cut_starts_after_crossing():
    import pytest
    from choice_cut import cutoff
    x=np.zeros((20000,46))
    x[:,9]=1.
    assert cutoff(x,'heading')==20000
    for sign in (-1,1):
        x[31,1]=sign
        assert cutoff(x,'heading')==32
        assert cutoff(x,'fixed')==5000
    with pytest.raises(ValueError):
        cutoff(x,'unknown')


def test_cut_reciprocal_contrast():
    from verify_choice_cut import contrast
    from threshold_motion import assess
    panel=np.random.default_rng(0).normal(size=(6,2,2,2,2))
    np.testing.assert_allclose(contrast(panel),assess(panel)['seed'])
