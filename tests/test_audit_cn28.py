import sys
from pathlib import Path

import pytest
sp = pytest.importorskip("scipy.sparse")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from audit_cn28 import chains


def test_anatomical_paths_count_once_and_threshold_every_edge():
    a = sp.csr_matrix([[0, 5, 3, 0], [0, 0, 0, 5], [0, 0, 0, 2], [9, 0, 0, 0]])
    groups = [[0], [1, 2], [3]]
    assert chains(a, groups, 1).tolist() == [[2]]
    assert chains(a, groups, 3).tolist() == [[1]]
    assert chains(a, groups, 6).tolist() == [[0]]
    with pytest.raises(ValueError):
        chains(a, [[0], [1, 2], [0]], 1)
