"""Matched controls and partial-file safety for Step 98 behavior."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import run_track_b as track  # noqa: E402
from score_track_b import summarize  # noqa: E402


def test_schedule_matches_seeds_and_keeps_shared_gate():
    params = {"duration_s": 120, "cast_overrides": {"cast_generator": {"gate_current_a": 8e-12}}}
    plan = track.jobs(params)
    assert len(plan) == len({(name, *args[:-1]) for name, args in plan}) == 122
    for name, args in plan:
        assert args[-1]["cast_overrides"]["cast_generator"]["gate_current_a"] == (0 if name == "gate_off" else 8e-12)
    assert params["cast_overrides"]["cast_generator"]["gate_current_a"] == 8e-12


def test_partial_rows_and_submicron_scores():
    rows = [(kind, dict(training=kind, seed=seed, group=group, condition=direction,
                        displacement_y_um=float(direction == "plus_y" and group == "A+") * effect))
            for kind, effect in (("paired", .003), ("fictive_punishment", -.002), ("learning_off", 0.))
            for seed in range(6) for group in ("A+", "B+") for direction in ("plus_y", "minus_y")]
    assert summarize(rows[:-1])["learning_pass"] is None
    report = summarize(rows)
    assert report["learning_pass"]
    assert report["learning"]["paired"]["positive"] == 6
    rows[-1][1]["displacement_y_um"] = .0001
    assert not summarize(rows)["learning_pass"]


def test_memory_stages_keep_weights_and_separate_omission_from_rest(monkeypatch):
    from unittest.mock import Mock

    import numpy as np

    import run_memory_stages as memory

    state = Mock(km=np.ones((1, 1)), km_initial=np.ones((1, 1)))
    monkeypatch.setattr(memory.cond, "_S", {"odor_a": [1], "odor_b": [2], "sugar": [3], "punish": [4], "bg": {}})

    def train(*args):
        state.km[:] = .9
        return state, "stripped"

    monkeypatch.setattr(memory.cond, "train", train)
    calls = []

    def simulate(net, duration, **kwargs):
        assert net == "stripped" and kwargs["plasticity"] is state and state.learn
        calls.append((duration, kwargs))
        state.km *= .9

    monkeypatch.setattr(memory.cond, "simulate", simulate)
    snapshots = list(memory.stages("brain", 2, "A+", "paired", "omission"))
    assert [k for k, _ in snapshots] == ["naive", "trained", "retained", "omission", "retrained"]
    assert [w.item() for _, w in snapshots] == pytest.approx([1., .9, .9**2, .9**5, .9**8])
    assert calls[0][0] == 20000 and not calls[0][1]["poisson_inputs"]
    assert all(not any(3 in rates for rates, _ in kw["extra_inputs"]) for _, kw in calls[1:4])
    assert all(3 in kw["extra_inputs"][0][0] for _, kw in calls[4:])
    assert len({kw["seed"] for _, kw in calls}) == 7
    calls.clear()
    list(memory.stages("brain", 2, "B+", "fictive_punishment", "rest"))
    assert all(not kw["poisson_inputs"] and not kw["extra_inputs"] for _, kw in calls[1:4])
    assert all(4 in kw["extra_inputs"][0][0] and 2 in kw["poisson_inputs"] for _, kw in calls[4:])


def test_memory_direction_and_matching():
    from score_track_b import memory_contrasts

    scores = {arm: {"naive": 0., "trained": -4., "retained": -3., arm: post, "retrained": -5.}
              for arm, post in (("omission", -1.), ("rest", -2.))}
    out = memory_contrasts(scores, "fictive_punishment")
    assert out["retention"] == 3.
    assert out["extinction_vs_rest"] == 1.
    assert out["extinction_vs_retained"] == 2.
    assert out["relearning_change"] == 4.
    assert out["relearning_direction"] == 5.
    scores["rest"]["trained"] = -3.
    with pytest.raises(ValueError):
        memory_contrasts(scores, "fictive_punishment")
