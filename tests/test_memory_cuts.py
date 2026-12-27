import sys
from pathlib import Path
from dataclasses import dataclass
import pytest
sp = pytest.importorskip("scipy.sparse")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from probe_memory_cuts import cut, score


@dataclass
class Net:
    weights: object
    index: dict


def test_cut_retains_input_and_other_edges():
    net = Net(sp.csr_matrix([[1, -2], [3, 0]]), {"a": 0, "b": 1})
    changed = cut(net, [("a", "b")])
    assert changed.weights.toarray().tolist() == [[1, 0], [3, 0]]
    assert net.weights[0, 1] == -2
    with pytest.raises(ValueError):
        cut(net, [("b", "b")])


def test_score_counts_absolute_difference_per_cell_and_rejects_ties():
    assert score([[2, -2]]*6, [[0, 0]]*5 + [[2, -2]])["passed"]
    assert not score([[2, -2]]*6, [[0, 0]]*4 + [[2, -2]]*2)["passed"]
    assert not score([[2, -2]]*6, [[0, 0]]*5 + [[30, -30]])["passed"]
