import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from forward_cells import partition,exchanges,CANDIDATES


def test_partition_by_id_and_check_layout():
    ids=np.array([*range(23),*CANDIDATES])
    data=np.full((2,29),100,dtype=np.uint8)
    np.testing.assert_array_equal(partition(ids,data),[[600,2300]]*2)
    ids[28]=88
    with pytest.raises(ValueError):
        partition(ids,data)


def test_replace_one_population_preserves_odor_baseline():
    p=np.array([[[[4,1]],[[0,2]],[[3,4]]],[[[0,3]],[[1,0]],[[0,0]]]])
    result=exchanges(p)
    np.testing.assert_array_equal(result[...,0],[[[5,1,4],[3,4,3]],[[5,6,8],[3,0,0]],[[5,2,7],[3,1,0]]])
