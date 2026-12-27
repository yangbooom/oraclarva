"""Check learned navigation job wiring without training or simulating a body."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import run_learned_navigation as learned  # noqa: E402


def test_body_receives_trial_seed_without_mutating_shared_parameters(monkeypatch):
    monkeypatch.setitem(learned._C, "ctx", Mock())
    monkeypatch.setattr(learned.cond, "_S", {"odor_a": "A", "odor_b": "B"})
    monkeypatch.setattr(learned.cond, "train", Mock(return_value=(Mock(), Mock())))

    class BodyRequested(Exception):
        pass

    make_larva = Mock(side_effect=BodyRequested)
    monkeypatch.setattr(learned.nav, "make_larva", make_larva)
    params = {"gradient": 100}
    for seed in (3, 5):
        with pytest.raises(BodyRequested):
            learned.run_one((seed, "A+", "plus_y", params))
        assert make_larva.call_args.args[0] == {"gradient": 100, "seed": seed}
        assert "seed" not in params


def test_learning_condition_and_submicron_displacement(monkeypatch):
    monkeypatch.setattr(learned, "_C", dict(ctx=Mock(), steer={}, a_left=[], a_right=[]))
    monkeypatch.setattr(learned.cond, "_S", {"odor_a": "A", "odor_b": "B", "app_local": [0], "av_local": [1]})
    plasticity = Mock(km=learned.np.ones((1, 2)), km_initial=learned.np.ones((1, 2)))
    train = Mock(return_value=(plasticity, Mock()))
    monkeypatch.setattr(learned.cond, "train", train)
    larva = Mock()
    larva.run.return_value = Mock(displacement_y_um=0.003, anatomical_forward_displacement_um=1.)
    monkeypatch.setattr(learned.nav, "make_larva", Mock(return_value=(larva, ())))
    monkeypatch.setattr(learned.nav, "BrainLoop", Mock(return_value=Mock(totals={"left": 1, "right": 1, "gate": 1})))
    monkeypatch.setattr(learned, "BrainStepper", Mock())
    row = learned.run_one((4, "B+", "minus_y", dict(gradient=5000, duration_s=20, orn_max_hz=150,
                                                   training="fictive_punishment")))
    assert train.call_args.args[1:] == ("B", "A", "fictive_punishment", 4)
    assert row["displacement_y_um"] == 0.003
