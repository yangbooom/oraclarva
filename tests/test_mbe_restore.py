from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from mbe_restore import restore
from score_mbe_restore import summarize


def test_restore_only_selected_synapses():
    w=csr_matrix(np.arange(16).reshape(4,4))
    v=csr_matrix(np.eye(4,dtype=int))
    before=w.toarray()
    selected=np.ix_([0,2],[1,2])
    expected=before.copy()
    expected[selected]=v.toarray()[selected]
    np.testing.assert_array_equal(restore(w,v,np.array([0,2]),[1,2]).toarray(),expected)
    np.testing.assert_array_equal(before,w.toarray())


def test_seed_signs_and_direction():
    x=np.zeros((6,2,2,2))
    x[:5,1]=1
    assert summarize(x)['supported'] and not summarize(x,True)['supported']
    assert summarize(-x,True)['supported']
    x[5,0]=6
    assert not summarize(x)['supported']
    with pytest.raises(ValueError):
        summarize(x[:-1])
    x[0,0,0,1]=np.nan
    with pytest.raises(ValueError):
        summarize(x)


def test_first_difference_keeps_timing_even_for_equal_counts():
    from mbe_timing import timing
    x=np.zeros((4000,2,9),dtype=int)
    x[800,0,7]=x[801,1,7]=1
    x[1100,1,4]=x[1101,0,4]=1
    result=timing(x)
    assert result['j1']==800 and result['PDM']==1100 and result['cast'] is None
    x[100,1,4]=1
    with pytest.raises(AssertionError):
        timing(x)


def test_panel_preserves_bilateral_and_zero_contrast():
    from score_mbe_panel import measure,classify
    x=np.zeros((20000,2,9),dtype=np.int64)
    assert measure(x)[0] is None
    x[11,0,5:7]=1
    t,d=measure(x)
    assert t==11 and d[0]==0
    x[22,1,6]=1
    assert measure(x)[1][0]==1
    assert classify(None,None)=='both_equal'
    assert classify(None,11)=='induced'
    assert classify(11,None)=='suppressed'
    assert classify(11,11)=='same_time'
    assert classify(11,12)=='shifted'
