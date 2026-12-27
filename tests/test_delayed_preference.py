import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from delayed_preference import measure


def test_requires_exact_prefix_and_finite_extension():
    trace = np.zeros((40000, 46))
    trace[-1, 1:39:3] = 2.e-6
    assert measure(trace, 0.)["y40"] == pytest.approx(2.)
    with pytest.raises(ValueError):
        measure(trace, 1.)
    trace[-2, 0] = np.nan
    with pytest.raises(ValueError):
        measure(trace, 0.)


def test_signed_summary_rejects_partial_seeds():
    from score_preference_extension import summarize
    rows = {i: {"B": -i, "reciprocal_um": -1.} for i in range(6)}
    scores = summarize(rows, "fictive_punishment")
    assert scores["B"]["expected"] == 5 and scores["B"]["mean"] == -2.5
    assert scores["reciprocal_um"]["passed"]
    assert not summarize(rows, "paired")["B"]["passed"]
    rows.pop(3)
    with pytest.raises(ValueError):
        summarize(rows, "paired")
