import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from continuous_experience import stimulus, Field, contrast


def test_schedule_and_world_field():
    from types import SimpleNamespace
    ids = dict(odor_a=[1], odor_b=[2], sugar=[3])
    assert stimulus(0, "A+", ids) == {1:150., 3:150.}
    assert stimulus(1999, "B+", ids) == {1:150.}
    assert stimulus(2000, "A+", ids) == {}
    assert stimulus(15000, "B+", ids) == {2:150.,3:150.}
    assert stimulus(17000, "B+", ids) == stimulus(18000, "A+", ids) == {}
    x = SimpleNamespace(x=0.,y=.00005)
    assert Field(1).sample(x,17.999) == .5
    assert Field(-1).sample(x,18.) == .25


def test_off_can_move_and_must_be_subtracted():
    v = {(learn, g, sign): 0. for learn in (True,False) for g in ("A+","B+") for sign in (1,-1)}
    v[True,"A+",1] = 8.
    v[False,"A+",1] = 9.
    assert contrast(v) == dict(on=8., off=9., corrected=-1.)
    v.pop((False,"B+",1))
    with pytest.raises(ValueError):
        contrast(v)
