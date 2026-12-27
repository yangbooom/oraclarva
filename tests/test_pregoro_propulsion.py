import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from pregoro_propulsion import FIELDS,summarize


def test_balanced_paired_effects_and_conservation():
    rows={(s,k):dict(zip(FIELDS,[s+k,1,4,k,3,-1,5,7+k])) for s in range(6) for k in (-1,1)}
    np.testing.assert_allclose(summarize(rows)['mean'],[2.5,1,4,0,3,-1,5,7])
    rows[2,1]['center']=0
    with pytest.raises(AssertionError):
        summarize(rows)
    del rows[2,1]
    with pytest.raises(ValueError):
        summarize(rows)
