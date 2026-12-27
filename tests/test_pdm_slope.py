import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from probe_pdm_slope import score  # noqa: E402


def test_falling_minus_rising_uses_same_seconds_and_reciprocal_signs():
    rows = []
    for seed in range(6):
        for odor in "AB":
            for group in ("A+", "B+"):
                value = int(group == "A+" and seed != 0) * (1 if odor == "A" else -1)
                rows.append(dict(seed=seed, group=group, odor=odor,
                                 bins_hz=[{"PDM-DN": x} for x in (40, 10-value, 10+2*value, 80)]))
    result = score(rows)
    assert result["combined"]["delta"] == [0.] + [3.] * 5
    assert result["rising"]["expected"] == result["falling"]["expected"] == 5
    assert result["B"]["passed"] and result["opposite_phases"]
    with pytest.raises(ValueError):
        score(rows[:-1])
    with pytest.raises(ValueError):
        score(rows + [rows[0]])
