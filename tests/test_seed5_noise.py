import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from seed5_noise import parse,prepare


def test_first_event_is_inclusive_and_sides_are_retained():
    x=np.zeros((20000,7),dtype=int)
    x[101,[0,1,4,6]]=[2,3,4,1]
    x[150,5]=1
    a,expected=prepare(x)
    assert expected==(101,2) and a.shape==(102,3)
    assert a[-1].tolist()==[2,3,4]
    assert parse('101 2',102)==expected
    assert parse('-1 0',102)==(None,0)
    for bad in ('102 1','-1 1','0 0','-2 0','0 4'):
        with pytest.raises(ValueError):
            parse(bad,102)


def test_missing_event_and_invalid_channels():
    x=np.zeros((20000,7))
    a,expected=prepare(x)
    assert expected==(None,0) and a.shape==(20000,3)
    for bad in (-1,0.5,np.nan):
        x[0,0]=bad
        with pytest.raises(ValueError):
            prepare(x)
