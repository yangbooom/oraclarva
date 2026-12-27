import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from check_android_learning_pair import check, compare_inputs, validate_result


def test_identical_input_except_gate():
    paired = {"brain.orn": b"left-right", "training.cfg": b"OLTRAIN1 3066 0 A+ paired 0.002 8\n6 1 2 3 4 5 6"}
    off = {**paired, "training.cfg": paired["training.cfg"].replace(b"paired", b"learning_off")}
    compare_inputs(paired, off)
    for key in off:
        with pytest.raises(ValueError):
            compare_inputs(paired, {**off, key: off[key]+b"x"})
    with pytest.raises(ValueError):
        compare_inputs(paired, paired)


def test_control_requires_unchanged_weights_and_matching_report():
    case = {"training": "learning_off"}
    result = dict(case=case, exact=True, differences={}, fields=25, phase="trained",
                  matrix_shape=[222,48], native_sha256="a"*64, python_sha256="a"*64,
                  changed_weights=0, increased_weights=0)
    validate_result(result, case)
    for change in (dict(changed_weights=1), dict(native_sha256="b"*64),
                   dict(case={"training":"paired"}), dict(fields=24)):
        with pytest.raises(ValueError):
            validate_result({**copy.deepcopy(result), **change}, case)


def test_saved_training_pair():
    local = ROOT/"data/local"
    if not (local/"conditioning98/off-seed0-A/comparison.json").exists():
        pytest.skip("local conditioning reports unavailable")
    assert check(local)["changed"] == {"paired":96,"learning_off":0}
