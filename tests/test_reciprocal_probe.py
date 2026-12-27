import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_reciprocal_probe import matched_score, sides


def test_reversed_group_order_and_missing_pairs():
    a = {("A+",1):20, ("A+",-1):2, ("B+",1):3, ("B+",-1):1}
    b = {("A+",1):10, ("A+",-1):2, ("B+",1):13, ("B+",-1):1}
    assert matched_score(a,b) == dict(A=16, B=4, reciprocal_um=10)
    b.pop(("A+",1))
    with pytest.raises(ValueError):
        matched_score(a,b)


def test_side_identity():
    import numpy as np
    l,r = sides(np.array([5,0,2,1,3,4]), np.array([1,2,1,2,1,2]))
    assert l.tolist()==[0,2,4] and r.tolist()==[5,1,3]
    with pytest.raises(ValueError):
        sides(np.arange(6), np.ones(6))


def test_reject_misfiled_or_nonfinite_result(tmp_path):
    import json
    from run_reciprocal_probe import read_trial
    path = tmp_path / "trial.json"
    row = dict(seed=0, condition="paired", group="B+", odor="B", sign=1, y_um=-2.)
    path.write_text(json.dumps(row))
    assert read_trial(path, 0, "paired", "B+", 1) == -2.
    for key, value in dict(seed=1, condition="learning_off", group="A+", odor="A",
                           sign=-1, y_um=float("nan")).items():
        path.write_text(json.dumps({**row, key: value}))
        with pytest.raises(ValueError):
            read_trial(path, 0, "paired", "B+", 1)
