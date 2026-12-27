"""Step 51: forward-only wave delay and the brain-driven crawl readout."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from oraclarva.axial import forward_intersegmental_delay_s  # noqa: E402
from oraclarva.steering import AxialSteeringLarva, load_axial_steering_config  # noqa: E402


def _synapse_delays(**overrides):
    config = json.loads(json.dumps(load_axial_steering_config()))
    larva = AxialSteeringLarva(config, axial_parameter_overrides=overrides)
    ids = larva.protocol.index_by_id
    by_pair = {(s.pre, s.post): s.delay_steps for out in larva.protocol.network.outgoing for s in out}
    forward = by_pair[ids["mechanosensory:shortening:A4"], ids["premotor:A27h:A3"]]
    backward = by_pair[ids["premotor:A18b:A3"], ids["premotor:A18b:A4"]]
    return forward, backward


def test_forward_delay_defaults_to_the_shared_delay_and_leaves_the_backward_chain():
    assert _synapse_delays() == (590, 590)
    assert _synapse_delays(forward_intersegmental_delay_s=0.44) == (440, 590)
    with pytest.raises(ValueError, match="forward intersegmental delay"):
        forward_intersegmental_delay_s({"intersegmental_delay_s": 0.59, "forward_intersegmental_delay_s": 0.0})


def test_forward_cycles_need_every_segment_once_in_order():
    from run_brain_crawl import forward_cycles

    full = {"A6": [0, 900, 5000, 10000], "A5": [600, 5600, 10600, 15600], "A4": [1200, 6200, 11200],
            "A3": [1800, 6800, 11800], "A2": [2400, 7400, 12400], "A1": [3000, 8000, 13000]}
    assert forward_cycles(full) == ([(600, 5600), (5600, 10600), (10600, 15600)], 0)
    stalled = {**full, "A2": [2400, 12400], "A1": [3000, 13000]}  # second wave stops at A3
    assert forward_cycles(stalled) == ([(600, 5600), (10600, 15600)], 1)
    swapped = {**full, "A1": [2300, 8000, 13000]}  # A1 before A2 in the first wave
    assert forward_cycles(swapped) == ([(5600, 10600), (10600, 15600)], 1)


def test_full_motion_includes_backward_and_unclassified_time():
    import numpy as np
    from run_brain_crawl import full_motion

    # Turn 90 degrees before retreating two microns along the new axis.
    xy = np.array([[0, 0], [3, 0], [3, -2], [3, -2]])
    result = full_motion(xy, np.array([0, 90, 90, 90]), [(0, 1)])
    assert result["signed_um"] == pytest.approx(1)
    assert result["valid_cycle_s"] == pytest.approx(.001)
    assert result["coverage"] == pytest.approx(1/3)
    assert full_motion(xy, np.zeros(4), [])["coverage"] == 0


def test_sign_seed_does_not_change_noise_seed(monkeypatch):
    from types import SimpleNamespace
    from oraclarva import brain_body

    monkeypatch.setattr(brain_body, "BrainStepper", lambda net, **kw: (net, kw["seed"]))
    ctx = SimpleNamespace(network=lambda seed: seed, background_hz=1, background_mv=1)
    assert brain_body.BrainContext.stepper(ctx, 5) == (5, 5)
    assert brain_body.BrainContext.stepper(ctx, 5, sign_seed=0) == (0, 5)


def test_interval_audit_reports_reasons():
    from run_brain_crawl import interval_audit

    spikes = {"A5": [1, 11, 21, 31, 41], "A4": [2, 12, 22, 23, 32],
              "A3": [3, 13, 24, 33], "A2": [4, 14, 25, 35], "A1": [5, 26, 34]}
    valid, counts = interval_audit(spikes)
    assert valid == [(1, 11)]
    assert counts == {"missing": 1, "multiple": 1, "order": 1}


def test_crawl_bands_include_only_documented_endpoints():
    from run_brain_crawl import in_band

    for metric, low, high in (("stride_um", 140, 179), ("period_s", 3.75, 6.12),
                              ("contraction_percent", 39, 54)):
        assert in_band(metric, low) and in_band(metric, high)
        assert not in_band(metric, low - 0.001)
        assert not in_band(metric, high + 0.001)


def test_crawl_summary_does_not_pass_rounded_misses():
    import numpy as np
    from run_brain_crawl import cycle_metrics, summarize

    lengths = np.full((3749, 12), 100.0)
    lengths[10, 4:10] = 61.04
    nodes = np.zeros((3750, 2))
    nodes[-1, 0] = 139.96
    metrics = cycle_metrics([(0, 3749)], lengths, nodes, {"A1": [2000]})
    row = {"all_cycles": metrics, "straight_cycles": None, "cast_bouts_per_min": 0}
    assert summarize([row])["all_cycles"]["runs_in_band"] == {
        "stride_um": 0, "period_s": 0, "contraction_percent": 0,
    }
    assert cycle_metrics([], lengths, nodes, {}) is None
