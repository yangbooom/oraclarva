from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from apl_feedback import cut


def test_cut_only_outgoing_kc_weights():
    w = csr_matrix([[0,-2,-3],[1,0,0],[0,1,0]])
    result = cut(w,[0],[1])
    assert result[0,1] == 0 and result[1,0] == 1
    assert result[0,2] == -3 and w[0,1] == -2
    with pytest.raises(ValueError):
        cut(w,[1],[0])
