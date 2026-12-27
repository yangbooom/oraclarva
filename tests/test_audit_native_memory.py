import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from audit_native_memory import evaluate


def test_reciprocal_sign_and_incomplete_probe():
    trials = [dict(group=g, odor=o, sign=s, displacement_y_um=s*(3 if g[0] == o else 1))
              for g in ("A+", "B+") for o in ("A", "B") for s in (-1, 1)]
    assert evaluate(trials, False) == {"A": 4, "B": 4, "reciprocal_um": 4}
    with pytest.raises(ValueError):
        evaluate(trials, True)
    with pytest.raises(ValueError):
        evaluate(trials[:-1]+trials[:1], False)
