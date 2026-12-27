from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_acquisition_gate import shares


def test_cancelling_contributions():
    x = np.arange(6)[:,None,None,None,None]*np.array([2,-1])[None,None,:,None,None]
    np.testing.assert_allclose(shares(x),[[2,-1]])
    with pytest.raises(ValueError):
        shares(x*0)


def test_arrival_windows_with_omission():
    from score_dan_arrivals import paired
    c = np.full((6,2,3,3,2,2),4)
    c[:,:,1:,:,0] += 1
    c[:,:,1:,:,1] -= 2
    np.testing.assert_array_equal(paired(c,np.array([2,-1])),
                                  [[[2,-1],[-4,2]],[[-4,2],[2,-1]]])
