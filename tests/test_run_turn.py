"""Run/turn chemotaxis pieces: segmentation, homolog tying, SEZ relay in the steering body."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import fit_l1em_celltype_scales as fit  # noqa: E402
import run_brain_odor_navigation as nav  # noqa: E402
from run_brain_chemotaxis import segment, turn_rate_by_bearing  # noqa: E402


def test_homolog_names_and_pair_groups():
    assert fit.homolog_name("LH-LN2_left") == "LH-LN2_right"
    assert fit.homolog_name("BR ; Right") == "BR ; Left"
    assert fit.homolog_name("MIXED forked left") == "MIXED forked right"
    assert fit.homolog_name("PDM-DN") is None
    names = {"a": "X_left", "b": "Y", "c": "X_right", "d": "Z left"}
    assert fit.pair_groups(["a", "b", "c", "d"], names) == [[0, 2], [1], [3]]


def test_expand_ties_grouped_coordinates():
    x = fit.expand(np.zeros(5), np.array([1.0, -2.0]), [[0], [2, 4]], None)
    assert x.tolist() == [1.0, 0.0, -2.0, 0.0, -2.0]


def test_segment_finds_turn_and_bearing_change():
    times = np.arange(0, 20, 0.05)
    bend = np.zeros_like(times)
    heading = np.full_like(times, 180.0)  # heading straight down a gradient that points to 0 deg
    turning = (times >= 8) & (times < 10)
    bend[turning] = 40.0
    heading[times >= 10] = 120.0  # the turn reduces |bearing| from 180 to 120
    seg = segment(times, bend, heading, gradient_deg=0.0)
    assert len(seg["turns"]) == 1
    turn = seg["turns"][0]
    assert abs(abs(turn["bearing_before_deg"]) - 180.0) < 1e-6
    assert turn["bearing_improved"]
    assert seg["runs_s"][0] == 8.0
    rates = turn_rate_by_bearing(times, seg["bearing_deg"], seg["turns"])
    assert rates["down"]["turns"] == 1 and rates["up"]["turns"] == 0


def test_make_larva_enables_sez_relay_only_when_asked():
    base = {"steering_current_a": 4e-10, "mdn_current_a": 1.5e-10, "forward_current_a": 2e-10, "cast_body": True}
    larva, bridges = nav.make_larva(base)
    assert "descending:SEZ-DN1" not in bridges
    larva, bridges = nav.make_larva(dict(base, sez_current_a=9e-10))
    assert "descending:SEZ-DN1" in bridges
    assert larva.axial_config["parameters"]["sez_dn1_inhibitory_current_a"] > 0
    larva, _ = nav.make_larva(dict(base, cast_overrides={"cast_generator": {"gate_current_a": 2e-10}}))
    assert larva.config["parameters"]["cast_generator"]["gate_current_a"] == 2e-10
    assert larva.config["parameters"]["cast_generator"]["mutual_inhibition_a"] == 1e-9


def test_crossed_inhibition_cancels_bilateral_steering_input():
    from oraclarva.body3d import Vec3
    from oraclarva.muscles import load_neural_muscle_identity_projection
    from oraclarva.steering import BilateralFieldSample, BilateralSteeringCircuit, load_axial_steering_config

    def relay_spikes(crossed, left_hz, right_hz):
        config = load_axial_steering_config()
        config["parameters"]["brain_steering_current_a"] = 4e-10
        config["parameters"]["brain_steering_crossed_inhibition_a"] = crossed
        circuit = BilateralSteeringCircuit(config, load_neural_muscle_identity_projection())
        rng = np.random.default_rng(0)
        v = Vec3(0.0, 0.0, 0.0)
        for i in range(3000):
            circuit.step(
                BilateralFieldSample(i / 1000, v, v, 0.5, 0.5),
                {"left": int(rng.poisson(left_hz / 1000)), "right": int(rng.poisson(right_hz / 1000))},
            )
        return circuit.spike_counts["field_sensory:left"], circuit.spike_counts["field_sensory:right"]

    tonic = relay_spikes(0.0, 46.0, 46.0)
    cancelled = relay_spikes(4e-10, 46.0, 46.0)
    assert sum(cancelled) < 0.25 * sum(tonic)
    left, right = relay_spikes(4e-10, 120.0, 20.0)
    assert left > right


def test_transducer_log_compression_and_name_gain_targets():
    from oraclarva.brain_body import OrnTransducer

    class _Brain:
        bg_prob = np.zeros(4)
        state = [None] * 5
        step = 0

    tr = OrnTransducer(_Brain(), np.array([0, 1]), log_c0=0.05)
    assert tr.compress(0.0) == 0.0 and abs(tr.compress(1.0) - 1.0) < 1e-12
    # equal relative steps give closer F steps than linear
    assert (tr.compress(0.2) - tr.compress(0.1)) > (tr.compress(0.9) - tr.compress(0.8))
    assert OrnTransducer(_Brain(), np.array([0]), log_c0=None).compress(0.3) == 0.3
