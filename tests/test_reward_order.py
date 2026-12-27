"""Order reversal uses the same three training windows and paired seed schedule."""
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_l1em_conditioning as cond  # noqa: E402


@pytest.mark.parametrize("second", [False, True])
def test_trial_sequence(monkeypatch, second):
    state = dict(kc=[], mbon=[], dan=[], modulation=[], eta=.002, da_threshold=8., sugar=[3], bg={})
    monkeypatch.setattr(cond, "_S", state)
    simulate = Mock()
    monkeypatch.setattr(cond, "simulate", simulate)
    plastic = Mock()
    monkeypatch.setattr(cond, "Plasticity", Mock(return_value=plastic))
    kwargs = {"reward_second": True} if second else {}
    cond.train(Mock(), [1], [2], "paired", 4, **kwargs)
    assert len(simulate.call_args_list) == 3
    for cycle, call in enumerate(simulate.call_args_list):
        assert call.args[1:] == (6000., {2 if second else 1: 150.}, (0., 2000.))
        assert call.kwargs["extra_inputs"] == (
            ({3: 150.}, (3000., 5000.) if second else (0., 2000.)),
            ({1 if second else 2: 150.}, (3000., 5000.)))
        assert call.kwargs["seed"] == 400 + cycle
        assert call.kwargs["plasticity"] is plastic
    assert not plastic.learn


def test_seed_counts_and_decimal_ties():
    from probe_reward_order import score
    rows = {(s, g): .02 + (.0001 if g == "B+" and s != 0 else 0.) for s in range(6) for g in ("A+", "B+")}
    assert score(rows)["positive"] == 5
    assert score(rows)["passed"]
    rows[1, "A+"] = .02009
    assert not score(rows)["passed"]
    rows[1, "A+"] = .02
    rows[0, "A+"] = .0205
    assert not score(rows)["passed"]
    del rows[0, "A+"]
    with pytest.raises(ValueError):
        score(rows)


def test_reciprocal_score_preserves_order_sign_and_ties():
    from probe_reward_order_response import reciprocal

    trials = {o: [] for o in "AB"}
    for s in range(6):
        for g in ("A+", "B+"):
            for o in "AB":
                v = (1. if o == "A" else -3.) if s and g == "A+" else 0.
                trials[o].append(dict(seed=s, group=g, valence=v, **{"PDM-DN": -v}))
    report = reciprocal(trials)
    assert report["valence"]["combined"]["delta"] == [0.] + [2.] * 5
    assert report["PDM-DN"]["combined"]["expected"] == 5
    assert report["PDM-DN"]["B"]["passed"]
    trials["B"].pop()
    with pytest.raises(ValueError):
        reciprocal(trials)
