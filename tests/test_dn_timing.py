import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from probe_dn_timing import compare  # noqa: E402


def test_aggregation_and_temporal_cancellation():
    a = np.zeros((4000, 2), dtype=np.uint8)
    b = a.copy()
    a[10, 1] = 1
    a[1001, 0] = b[1001, 1] = 1
    a[1030, 1] = b[1050, 1] = 1
    b[2999, 0] = 1
    a[3000, 1] = 1
    r = compare(a, b)
    assert r["first_ms"] == 10 and r["first_cell_ms"] == 1001 and r["first_sum_ms"] == 1030
    assert r["l1"] == [5, 3, 1]
    assert r["cancelled"] == [True, False]
    assert r["first_per_cell_ms"] == [1001, 1001]
    assert compare(a, a)["first_ms"] is None
    assert not any(compare(a, a)["cancelled"])
