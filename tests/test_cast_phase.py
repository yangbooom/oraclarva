import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_cast_phase import phase


def test_after_peak_order_and_multiple_possible_chains():
    waves = [[0, 10, 500], [850], [1510], [2100], [2700]]
    assert phase(waves, 0) == (10, True)
    assert phase(waves, 500) == (5000, False)
    assert phase([[1], [2], [3], [4], [5]], 0) == (1, False)
