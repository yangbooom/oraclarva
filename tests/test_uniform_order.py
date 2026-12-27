import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from uniform_order import compare


def test_no_event_ties_and_early_motion():
    a = np.zeros((8,46))
    b = a.copy()
    fields = {(o,k):(a,b) for o in 'AB' for k in (-1,1)}
    assert not compare(a,b,fields)['precedes']
    b[2,38]=1e-12
    b[5,0]=2e-6
    x = a.copy()
    x[5,0]=1
    fields['B',1]=(x,b)
    r=compare(a,b,fields)
    assert r['position']==2 and r['micron']==5
    assert r['precedes'] and not r['micron_precedes']
    x[2,3]=1
    assert not compare(a,b,fields)['precedes']
    fields.pop(('A',-1))
    with pytest.raises(ValueError):
        compare(a,b,fields)
