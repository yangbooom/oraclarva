from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from order_movement import combine


def test_balanced_order_requires_all_pairs():
    a = {s:-4. for s in range(6)}
    b = {s:2. for s in range(6)}
    report = combine(a,b)
    assert report["second"]["passed"]
    assert report["balanced"]["values"] == [-1.]*6
    assert not report["passed"]
    b.pop(3)
    with pytest.raises(ValueError):
        combine(a,b)
