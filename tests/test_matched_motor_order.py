import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from matched_motor_order import identify,NAMES
from cast_motion_order import order


def test_separate_pdm_targets_and_mixed():
    for i,name in enumerate(NAMES):
        masks=[1 if j&(1<<i) else 2 for j in range(32)]
        assert identify(masks)==name
        masks[7]=3
        assert identify(masks)=='mixed'
    with pytest.raises(ValueError):
        identify([1]*32)


def test_first_position_divergence_ends_common_history():
    a=np.zeros((6,46))
    b=a.copy()
    ea=np.zeros((6,7))
    eb=ea.copy()
    a[2:,8]=1
    ea[4,6]=1
    assert order(a,b,ea,eb)==('motion_first',2,4,6)
    ea[1,5]=1
    with pytest.raises(AssertionError):
        order(a,b,ea,eb)
    a[1,45]=1
    assert order(a,b,ea,eb)==('cast_first',2,1,1)
