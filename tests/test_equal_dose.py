import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from equal_dose import gain
from probe_memory_transfer import intensity


def test_equal_positive_input():
    g = gain()
    a = .5
    total = 0
    for i in range(3000):
        a += (intensity(i)-a)*.001
        total += max(0,intensity(i)-a)*g*.001
    assert total == pytest.approx(300.)
    assert 0 < g < 48000
