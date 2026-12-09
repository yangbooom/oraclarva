"""Cast body: crossed relaxation, nerve-cord cast generator, sweep metric."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from oraclarva.body3d import Vec3  # noqa: E402
from oraclarva.muscles import load_neural_muscle_identity_projection  # noqa: E402
from oraclarva.steering import (  # noqa: E402
    AxialSteeringLarva,
    BilateralFieldSample,
    BilateralSteeringCircuit,
    PlanarLinearField,
    cast_body_config,
    load_axial_steering_config,
)
from run_brain_cast import body_bend_deg, head_sweeps  # noqa: E402

PROJECTION = load_neural_muscle_identity_projection()


def _circuit(config):
    config["parameters"]["brain_steering_current_a"] = 4e-10
    return BilateralSteeringCircuit(config, PROJECTION)


def _cast_spikes(circuit, gate_hz, seconds, seed=0):
    rng = np.random.default_rng(seed)
    v = Vec3(0.0, 0.0, 0.0)
    left, right = [], []
    for i in range(int(seconds * 1000)):
        before = (circuit.spike_counts["cast:left"], circuit.spike_counts["cast:right"])
        circuit.step(
            BilateralFieldSample(i / 1000, v, v, 0.5, 0.5),
            {
                "left": int(rng.poisson(0.046)),
                "right": int(rng.poisson(0.046)),
                "gate": int(rng.poisson(gate_hz / 1000)),
            },
        )
        left.append(circuit.spike_counts["cast:left"] - before[0])
        right.append(circuit.spike_counts["cast:right"] - before[1])
    return np.array(left), np.array(right)


def test_default_circuit_has_no_cast_nodes_and_no_relaxation():
    circuit = _circuit(load_axial_steering_config())
    assert not any(label.startswith("cast:") for label in circuit.labels)
    v = Vec3(0.0, 0.0, 0.0)
    for i in range(50):
        frame = circuit.step(BilateralFieldSample(i / 1000, v, v, 0.5, 0.5), {"left": 3, "right": 0})
        assert frame.contralateral_relaxation_by_channel == {}


def test_relaxation_needs_the_cast_generator_and_follows_cast_spikes():
    config = load_axial_steering_config()
    config["parameters"]["contralateral_relaxation_s_1"] = 10.0
    circuit = _circuit(config)  # no cast generator: crawl steering unaffected
    v = Vec3(0.0, 0.0, 0.0)
    for i in range(200):
        frame = circuit.step(BilateralFieldSample(i / 1000, v, v, 0.5, 0.5), {"left": 2, "right": 0})
        assert frame.contralateral_relaxation_by_channel == {}
    circuit = _circuit(cast_body_config())
    rng = np.random.default_rng(0)
    seen = set()
    for i in range(3000):
        frame = circuit.step(
            BilateralFieldSample(i / 1000, v, v, 0.5, 0.5),
            {"left": int(rng.poisson(0.2)), "right": 0, "gate": int(rng.poisson(0.2))},
        )
        seen |= set(frame.contralateral_relaxation_by_channel)
    assert ("A1", "right") in seen  # left cast neuron fired first and relaxed the right side


def test_cast_generator_is_silent_at_rest_and_alternates_when_gated():
    rest_l, rest_r = _cast_spikes(_circuit(cast_body_config()), gate_hz=2.0, seconds=5.0)
    assert rest_l.sum() + rest_r.sum() == 0
    left, right = _cast_spikes(_circuit(cast_body_config()), gate_hz=200.0, seconds=12.0)
    bins_l = left.reshape(-1, 500).sum(axis=1)
    bins_r = right.reshape(-1, 500).sum(axis=1)
    dominant = np.sign(bins_l - bins_r)
    dominant = dominant[dominant != 0]
    switches = int((np.diff(dominant) != 0).sum())
    assert bins_l.sum() > 100 and bins_r.sum() > 100
    assert 3 <= switches <= 12  # about 0.3 Hz: one switch per ~1.5 s


def test_cast_body_bends_both_ways_when_the_gate_is_driven():
    larva = AxialSteeringLarva(cast_body_config())
    larva.config["parameters"]["brain_steering_current_a"] = 4e-10
    rng = np.random.default_rng(0)

    def steering():
        return {
            "left": int(rng.poisson(0.046)),
            "right": int(rng.poisson(0.046)),
            "gate": int(rng.poisson(0.2)),
        }

    result = larva.run(
        PlanarLinearField(),
        posterior_touch=False,
        duration_s=6.0,
        record_trajectory_interval_s=0.1,
        descending_spike_source=lambda t, dt, sample: {},
        steering_spike_source=steering,
    )
    bends = [body_bend_deg(s["nodes_um"]) for s in result.trajectory_samples]
    assert max(bends) > 30.0
    assert min(bends) < -30.0


def test_head_sweeps_follow_start_and_end_thresholds():
    trace = [0, 15, 25, 40, 30, 12, 8, 0, -22, -35, 5, 0, 18, 0]
    sweeps = head_sweeps(trace)
    assert sweeps == [(2, 6, 40.0), (8, 10, -35.0)]


def test_cast_tonic_subtraction_follows_pdm_rises_not_its_level():
    def run(tonic):
        overrides = {"gate_current_a": 1.2e-11}
        if tonic:
            overrides.update(tonic_tau_s=2.0, tonic_fraction=1.0)
        circuit = _circuit(cast_body_config({"cast_generator": overrides}))
        rng = np.random.default_rng(0)
        v = Vec3(0.0, 0.0, 0.0)
        counts = []
        for i in range(14000):
            rate = 100.0 if i >= 10000 else 17.0
            before = circuit.spike_counts["cast:left"] + circuit.spike_counts["cast:right"]
            circuit.step(BilateralFieldSample(i / 1000, v, v, 0.5, 0.5), {"left": 0, "right": 0, "gate": int(rng.poisson(rate / 1000))})
            counts.append(circuit.spike_counts["cast:left"] + circuit.spike_counts["cast:right"] - before)
        return np.array(counts[10000:]).reshape(4, 1000).sum(axis=1)

    plain = run(False)
    tonic = run(True)
    # a step up in PDM-DN activity starts casting with or without the slow
    # interneuron; with it, casting stops once the new level is tonic
    assert tonic[0] > 0 and plain[0] > 0
    assert tonic[-1] <= 0.1 * plain[-1]


def _bg_counts(balanced, gate_hz, background_hz=200.0, seconds=20.0):
    overrides = {"gate_current_a": 0.9e-11, "background_hz": background_hz, "background_current_a": 5e-11, "background_seed": 3}
    if balanced:
        overrides["background_balanced"] = True
    circuit = _circuit(cast_body_config({"cast_generator": overrides}))
    rng = np.random.default_rng(0)
    v = Vec3(0.0, 0.0, 0.0)
    total = lockstep = 0
    for i in range(int(seconds * 1000)):
        before = (circuit.spike_counts["cast:left"], circuit.spike_counts["cast:right"])
        circuit.step(BilateralFieldSample(i / 1000, v, v, 0.5, 0.5), {"left": 0, "right": 0, "gate": int(rng.poisson(gate_hz / 1000))})
        dl = circuit.spike_counts["cast:left"] - before[0]
        dr = circuit.spike_counts["cast:right"] - before[1]
        total += dl + dr
        lockstep += int(bool(dl and dr))
    return total, lockstep


def test_balanced_background_keeps_climbing_silent_and_breaks_lockstep():
    """Step 44: excitatory-only background lowers the effective threshold so
    the up-run PDM-DN level (~10 Hz) casts; a zero-mean background does not,
    yet still breaks the left-right lockstep that a noise-free gate gives."""
    assert _bg_counts(False, 10.0)[0] > 5
    assert _bg_counts(True, 10.0)[0] == 0
    total, lockstep = _bg_counts(True, 35.0)
    assert total > 50 and lockstep <= 0.05 * total
    noiseless, noiseless_lock = _bg_counts(False, 35.0, background_hz=0.0)
    assert noiseless > 0 and noiseless_lock * 2 == noiseless
