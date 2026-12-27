from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from probe_memory_transfer import contrast, intensity


def test_counterfactual_contrast():
    rows = [{"seed": i, "group": group, "PDM-DN": 3 if group == "A+" and i != 0 else 4}
            for i in range(6) for group in ("B+", "A+")]
    assert contrast(rows, "PDM-DN", -1)["passed"]
    assert not contrast(rows, "PDM-DN", 1)["passed"]
    with pytest.raises(ValueError):
        contrast(rows[:-1], "PDM-DN", -1)
    with pytest.raises(ValueError):
        contrast(rows + [rows[0]], "PDM-DN", -1)


def test_fixed_ramp_is_shared_and_bounded():
    assert intensity(0) == intensity(999) == .5
    assert intensity(1999) == .6
    assert intensity(2999) == .5
    assert intensity(3999) == .5


def test_neural_extinction_checks_time_matched_rest():
    from probe_memory_stages import evaluate
    scores = [dict(trained=4, retained=3, omission=2, rest=1, retrained=4)] * 6
    result = evaluate(scores)
    assert result["retained"]["passed"]
    assert result["vs_retained"]["passed"]
    assert not result["vs_rest"]["passed"]
    assert result["reacquired"]["passed"]
    with pytest.raises(ValueError):
        evaluate(scores[:-1])


def test_matched_training_drive_edges():
    from probe_memory_transfer import square_rates
    for ms in (999, 3000):
        assert not square_rates(ms, [2, 8])
    for ms in (1000, 2999):
        assert square_rates(ms, [2, 8]) == {2:150., 8:150.}
