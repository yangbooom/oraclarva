from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_j1_order_cross import summarize,counts


def test_all_sources_and_both_histories_required():
    x=np.zeros((6,2,2,2))
    x[:,1]=-1
    x[:,:,1]+=3
    assert summarize(x)['supported']
    x[:2,1,1,1]=3
    assert summarize(x)['negative']==4 and not summarize(x)['supported']
    with pytest.raises(ValueError):
        summarize(x[:5])


def test_preserve_large_spike_counts():
    x=np.zeros((300,2,19),dtype=np.uint8)
    x[:,1,7:9]=1
    assert counts(x)[1,0]==600


def test_no_sugar_split_does_not_confuse_the_two_baselines():
    from score_j1_omit import split
    parts=split(np.array([2,6]),np.array([3,3]),np.array([0,5]))
    np.testing.assert_array_equal(parts,[[2,1],[-1,3],[3,-2]])
