import sys
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from probe_cn28 import reciprocal, positive


def test_abs_applied_after_reciprocal_per_neuron():
    values = {("A+", "A"): [4, 0], ("B+", "A"): [0, 6],
              ("A+", "B"): [4, 0], ("B+", "B"): [0, 2]}
    assert reciprocal(values) == 1.
    values.pop(("A+", "B"))
    with pytest.raises(ValueError):
        reciprocal(values)


def test_only_five_strict_and_positive_mean():
    assert positive([1]*5+[0])
    assert not positive([1]*4+[0, 0])
    assert not positive([1]*5+[-6])
