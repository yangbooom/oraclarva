import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from memory_restoration import validate


def test_only_post_training_values_may_differ():
    ref = dict(seed=1, group="A+", learn=True, sign=-1, start_um=1., changed=1,
               training={"pose":"a","counts":"b","km":"c"}, delta_um=2., pdm=20)
    validate(dict(ref, delta_um=0., pdm=10),ref)
    for k,v in dict(start_um=2., sign=1, training={}, changed=3).items():
        with pytest.raises(ValueError):
            validate({**ref,k:v},ref)
