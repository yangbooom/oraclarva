"""Tests use only synthetic saved rows, without running a brain or body."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_continuous_experience import summarize  # noqa: E402


def fixture():
    return [dict(seed=s, learn=a, group=g, sign=k, changed=int(a) * (s + 1),
                 start_um=(10 + int(a)) * (g == "A+"), delta_um=int(a) * (g == "A+") * k,
                 pdm=20 + int(a) * 4 * (g == "B+"),
                 training=dict(km="learned" if a else "original", pose=g, counts=g))
            for s in range(6) for a in (True, False) for g in ("A+", "B+") for k in (1, -1)]


def test_matching_counts_once_and_pdm_units():
    rows = fixture()
    out = summarize(rows)
    assert out["passed"] and out["n"] == 48
    assert out["unique_training_groups"] == 24
    seed = out["seeds"][0]
    assert seed["corrected"]["m4_um"] == 2.
    assert seed["corrected"]["start_gap_um"] == 1.
    assert seed["corrected"]["pdm_gap_spikes"] == 4.
    assert seed["on"]["changed"] == [1, 1]
    partial = summarize(rows[:-1])
    assert partial["passed"] is None
    assert partial["bounds"]["corrected"] == [5, 6]


@pytest.mark.parametrize("key,value", [("changed", 0), ("start_um", 123.), ("training", {})])
def test_mismatched_mirrors_fail(key, value):
    rows = fixture()
    rows[0][key] = value
    with pytest.raises(ValueError):
        summarize(rows)


def test_cross_group_off_weight_mismatch_and_duplicate_rejected():
    rows = fixture()
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]])
    for row in rows:
        if row["group"] == "A+" and not row["learn"]:
            row["training"]["km"] = "wrong"
    with pytest.raises(ValueError):
        summarize(rows)
