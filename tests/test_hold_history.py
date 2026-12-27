import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_hold_history import effect


def test_effect_signed_and_interacting():
    # rows change the body, columns change the sensory history
    y=np.array([[1.,-3.],[4.,-8.]])
    r=effect(y)
    assert r==dict(history=-8.,body=-1.,interaction=-8.,dominant=True)
    assert effect(y.T)['dominant'] is False
    assert not effect(np.zeros((2,2)))['dominant']


def test_effect_requires_all_crosses():
    with pytest.raises(ValueError):
        effect(np.zeros((1,2)))
    with pytest.raises(ValueError):
        effect(np.array([[1,2],[3,np.nan]]))
