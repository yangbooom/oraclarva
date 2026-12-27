from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_j1_relays import summarize


def test_silence_is_not_cancellation():
    x=np.zeros((6,2,20))
    assert summarize(x)['cancellation'] is None
    x[:5,:,1]=-2
    x[:5,:,2]=1
    r=summarize(x)
    assert r['negative']==5 and r['opposing']==10 and r['zero']==2
    assert r['negative_bins']==[2] and r['positive_bins']==[3]
    assert r['cancellation']==pytest.approx(2/3)


def test_sources_must_agree_within_seed():
    x=np.ones((6,2,20))
    x[:,1]*=-2
    r=summarize(x)
    assert r['mean']<0 and r['negative']==0 and not r['negative_bins']
    assert r['cancellation']==0
    with pytest.raises(ValueError):
        summarize(x[:5])
