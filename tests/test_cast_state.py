from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_cast_state import score,START


def test_common_suffix_boundary():
    x=np.zeros((4,20000-START,10))
    x[1::2,2,9]=3
    x[3,16472-START,2:5]=1
    x[:,16473-START:,9]=-1
    x[0,16473-START,3]=1
    result=score(x)
    assert result['events'][0]==[[],[]]
    assert result['events'][3]==[[16472],[16472]]
    assert result['last_stim']==START+2 and result['stimulus_count']==3
    assert result['last_pdm']==16472
    x[2,0,5]=1
    with pytest.raises(AssertionError):
        score(x)
