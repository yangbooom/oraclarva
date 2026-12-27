import sys
from pathlib import Path

import pytest

sp = pytest.importorskip("scipy.sparse")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_memory_routes import contrasts, routes


def test_routes_filter_both_legs_and_exclude_loops():
    graph = sp.csr_matrix([[5, 4, 1, 3], [0, 0, 0, 2], [0, 0, 0, 5], [0, 0, 0, 8]])
    assert set(routes(graph, [0], [3], 1)) == {(0, 3), (0, 1, 3), (0, 2, 3)}
    assert list(routes(graph, [0], [3], 3)) == [(0, 3)]


def test_contrasts_check_archive():
    rows = [dict(condition="paired", seed=s, group=g, bins_hz=[{"x": v}]*4, x=v)
            for s in range(6) for g, v in [("A+", 2), ("B+", 5)]]
    assert contrasts(rows, "paired", ["x"]) == {"x": [-3]*6}
    with pytest.raises(ValueError):
        contrasts(rows + rows[:1], "paired", ["x"])
    rows[0]["x"] = 3
    with pytest.raises(ValueError):
        contrasts(rows, "paired", ["x"])
