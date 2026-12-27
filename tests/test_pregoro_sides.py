import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from pregoro_sides import sides,exchange


def test_sides_use_ids_not_column_order():
    ids=np.array([326,*range(27),234])
    x=np.full((1,29),20,dtype=np.uint8)
    x[0,0]=2
    np.testing.assert_array_equal(sides(ids,x),[[20,2,540]])
    ids[0]=1
    with pytest.raises(ValueError):
        sides(ids,x)


def test_remainder_retains_both_omission_cells():
    p=np.array([[[[3,2,4]],[[0,3,1]],[[1,1,2]]]])
    out=exchange(p)
    np.testing.assert_array_equal(out[:,0,:,0],[[9,6,7],[9,10,8],[9,6,7]])
    np.testing.assert_array_equal(out.sum(0)-2*p[:,:1].sum(-1),p.sum(-1))
