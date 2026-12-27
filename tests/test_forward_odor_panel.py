import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from forward_odor_prefix import classify
from forward_odor_panel import preference


def test_forward_reproduction_required():
    with pytest.raises(ValueError):
        classify(5,[5,5,-1,-1,3])
    assert classify(5,[5,5,-1,-1,-1])=='identical'
    assert classify(5,[5,-1,2,3,-1])=='lost'
    assert classify(5,[5,2,2,3,-1])=='earlier'


def test_reciprocal_axes_and_censored_wait():
    t=np.array([[[2,6],[9,4]],[[20000,5],[20000,20000]]])
    np.testing.assert_array_equal(preference(t),[[7,2],[0,-19995]])
