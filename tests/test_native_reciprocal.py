"""B readout comparison only, no neural or body simulation."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from check_native_preference import reciprocal_references, compare_b


def test_b_y_and_cast_must_both_match(tmp_path):
    directory = tmp_path/"paired"/"0"
    directory.mkdir(parents=True)
    for sign in (-1,1):
        row = dict(seed=0, group="B+", sign=sign, condition="paired", odor="B", y_um=0., cast_steps=1)
        (directory/f"B+_{sign}.json").write_text(json.dumps(row))
    pair = reciprocal_references(tmp_path, 0, "B+", "paired")
    trace = np.zeros((20000,46))
    trace[0,45] = 1
    assert compare_b(trace, pair["plus_y"])["exact"]
    trace[1,45] = 1
    assert not compare_b(trace, pair["minus_y"])["exact"]
    trace[1,45] = 0
    trace[-1,1] = 1e-15
    assert not compare_b(trace, pair["minus_y"])["exact"]
    trace[1,0] = np.nan
    with pytest.raises(ValueError):
        compare_b(trace,pair["plus_y"])
    for field, value in (("group","A+"), ("odor","A"), ("cast_steps",-1), ("cast_steps",1.5)):
        (directory/"B+_1.json").write_text(json.dumps(row|{field:value}))
        with pytest.raises(ValueError):
            reciprocal_references(tmp_path, 0, "B+", "paired")
