"""Observe both touch inputs at the runner boundary, without simulating a body."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_brain_touch_mujoco as touch  # noqa: E402


@pytest.mark.parametrize("condition,brain,cord,lesion", [
    ("spontaneous", False, False, False),
    ("head_touch", True, True, False),
    ("head_touch_mdn_lesion", True, True, True),
    ("brain_touch_only", True, False, False),
    ("cord_touch_only", False, True, False),
])
def test_touch_routes(monkeypatch, condition, brain, cord, lesion):
    observed = {}
    loop = SimpleNamespace(descending=None, steering=None, totals={"MDN": 0}, extra_rates=None)
    ctx = SimpleNamespace(groups={"touch_II_III": [7]})
    monkeypatch.setattr(touch, "_C", {"ctx": ctx, "steer": None})

    def run(field, **kw):
        observed.update(kw)
        samples = [dict(time_s=t, nodes_um=[[100.,0.], [0.,0.]]) for t in range(41)]
        return SimpleNamespace(trajectory_samples=samples, axial_spike_counts={})

    def make(args):
        assert bool(args["lesion_axial"]) == lesion
        return SimpleNamespace(run=run), ("descending:MDN",)

    def build(ctx, seed, steer, hz, bridges, *args):
        assert ("descending:MDN" not in bridges) == lesion
        return loop

    monkeypatch.setattr(touch.nav, "make_larva", make)
    monkeypatch.setattr(touch.nav, "BrainLoop", build)
    row = touch.run_one((0, condition, dict(touch_at=12., touch_s=.5, touch_hz=150.,
                                            duration_s=40., orn_max_hz=150.,
                                            backup_window_s=10., resume_window_s=15.)))
    assert observed["anterior_touch"] is cord
    assert (loop.extra_rates is not None) is brain
    if brain:
        assert loop.extra_rates(12) == {7: 150.}
        assert not loop.extra_rates(12.5)
    assert row["readout_windows_s"] == [10., 15.]
    assert condition in touch.summarize([row])


def test_unknown_route_fails():
    with pytest.raises(ValueError):
        touch.run_one((0, "typo", {}))


def test_paired_schedule_uses_reference_and_both_routes():
    from run_touch_routes import route_jobs
    from oraclarva.research_baseline import baseline
    jobs = route_jobs()
    assert len(jobs) == 12
    assert {(s, c) for s, c, _ in jobs} == {
        (s, c) for s in range(6) for c in ("brain_touch_only", "cord_touch_only")}
    for _, _, p in jobs:
        assert (p["touch_at"], p["duration_s"], p["backup_window_s"], p["resume_window_s"]) == (12, 40, 10, 15)
        for k, v in baseline()["parameters"].items():
            if k != "duration_s":
                assert p[k] == v


def test_recovery_wave_requires_complete_order_within_window():
    times = {f"A{i}": [10., 22. + (5-i)*.2, 27. + (5-i)*.2, 32. + (5-i)*.2]
             for i in range(1, 7)}
    times["A2"].append(29.)
    times["A2"].sort()
    assert touch.recovery_waves(times, 22., 37.) == [(22., 27.)]
    assert touch.recovery_waves(times, 22.1, 37.) == []
    assert touch.recovery_waves(times, 22., 26.99) == []
