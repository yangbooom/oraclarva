"""One-ms Step 98 controller parity, without advancing the brain or physics."""
from pathlib import Path
from math import exp
import shutil
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_mobile_cast import export_cast  # noqa: E402
from oraclarva.steering import BilateralFieldSample  # noqa: E402


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17")
    path = tmp_path_factory.mktemp("cast") / "probe"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Werror", "-ffp-contract=off",
                    "native/lif_core.cpp", "native/mobile_cast.cpp", "native/mobile_cast_probe.cpp",
                    "-o", path], check=True, cwd=ROOT)
    return path


def vector(index, currents):
    values = np.zeros(len(index))
    for source, amp in currents.items():
        values[index[source]] = amp
    return values


def state(network):
    return [network.voltage_v, network.excitatory_current_a, network.inhibitory_current_a]


def python_fixture(larva, rows):
    c, h = larva.circuit, larva.turn_hold
    a, thor = larva.protocol, larva.thoracic
    sides = ("left", "right")
    drive = np.zeros((6, 2))
    held = {}
    frames = []
    for tick, (left, right, pdm, *waves) in enumerate(rows):
        t = tick * .001
        sample = BilateralFieldSample(t, None, None, tick % 2, 1 - tick % 2)
        output = c.step(sample, {"left": left, "right": right, "gate": pdm})
        direct = output.motor_current_by_source
        currents = dict(direct)
        for key, value in held.items():
            if key in a.index_by_id:
                currents[key] = currents.get(key, 0.) + value
        a1 = {k: v for k, v in direct.items() if k in thor.a1_sources}
        extra = {k: v for k, v in held.items() if k in thor.index}
        pulse = np.array([[output.contralateral_relaxation_by_channel.get((f"A{i}", x), 0.)
                           for x in sides] for i in range(1, 7)])
        drive = np.maximum(drive * exp(-.001 / c.parameters["contralateral_relaxation_tau_s"]), pulse)
        cast = [f"cast:{x}" in c.last_spiked for x in sides]
        for side, fired in zip(sides, cast, strict=True):
            if fired:
                h.cast_spike(side, t)
        for segment, fired in zip(h.segments, waves, strict=True):
            if fired:
                h.wave_spike(segment, t)
        h.advance(t)
        held = h.motor_currents()
        frames.append(np.concatenate([
            vector(a.index_by_id, currents), vector(a.index_by_id, a1), vector(thor.index, extra),
            pulse.ravel(), drive.ravel(), cast, *state(c.network), *state(h.network),
            list(h.trace.values()), [c.cast_gate, *c.cast_adaptation.values()]]))
    return np.stack(frames)


def fixed_input(side=True, gate=True, wave=True):
    return [[int(side and i % 41 == 0), int(side and i % 53 == 2),
             2 * int(gate and i % 400 < 30),
             *(int(wave and i % 450 == 250 - j * 20) for j in range(9))] for i in range(1600)]


def native_frames(probe, path, rows):
    payload = "".join(" ".join(map(str, row)) + "\n" for row in rows).encode()
    raw = subprocess.check_output([probe, path], input=payload)
    return np.frombuffer(raw, dtype=np.float64).reshape(len(rows), -1)


@pytest.mark.parametrize("seed", [0, 5])
def test_cast_hold_controller(probe, tmp_path, seed):
    path = tmp_path / "cast"
    larva = export_cast(path, seed)
    rows = fixed_input()
    expected = python_fixture(larva, rows)
    assert all(larva.circuit.spike_counts["cast:" + side] for side in ("left", "right"))
    assert larva.turn_hold.shift_events > 0
    assert expected[:, 344:688].any() and expected[:, 688:842].any()
    np.testing.assert_array_equal(native_frames(probe, path, rows), expected)


def test_reject_malformed_and_negative_input(probe, tmp_path):
    path = tmp_path / "cast"
    export_cast(path, 1)
    bad = subprocess.run([probe, path], input=b"-1 0 0 0 0 0 0 0 0 0 0 0\n", capture_output=True)
    assert bad.returncode != 0
    path.write_text("OLCAST01\n")
    assert subprocess.run([probe, path], input=b"", capture_output=True).returncode != 0


@pytest.mark.parametrize("seed", [0, 5])
def test_gate_and_lateralization_at_fixed_input(probe, tmp_path, seed):
    """One input at a time, paired PCG draws. No live brain or body."""
    path = tmp_path / "cast"
    export_cast(path, seed)

    base = native_frames(probe, path, fixed_input())
    no_side = native_frames(probe, path, fixed_input(side=False))
    no_gate = native_frames(probe, path, fixed_input(gate=False))
    no_wave = native_frames(probe, path, fixed_input(wave=False))
    cast, pulse, hold = slice(866, 868), slice(842, 854), slice(688, 842)
    for name, arr in (("full", base), ("no_side", no_side), ("no_gate", no_gate), ("no_wave", no_wave)):
        print(seed, name, arr[:, cast].sum(axis=0), "thoracic pC", arr[:, hold].sum() * 1e9,
              "axial pC", arr[:, :344].sum() * 1e9,
              "axial difference ticks", (arr[:, :344] != base[:, :344]).any(axis=1).sum())
    assert not no_gate[:, cast].any() and not no_gate[:, :842].any()
    assert not np.array_equal(no_side[:, :344], base[:, :344])
    np.testing.assert_array_equal(no_side[:, hold], base[:, hold])
    assert no_side[:, cast].any() and no_side[:, hold].any()
    assert (no_side[:, pulse][:, 0] != no_side[:, pulse][:, 1]).any()
    np.testing.assert_array_equal(no_side[:, cast], base[:, cast])
    np.testing.assert_array_equal(no_wave[:, cast], base[:, cast])
    assert not np.array_equal(no_wave[:, hold], base[:, hold])


@pytest.mark.parametrize("seed", [0, 17])
def test_coincident_cast_and_all_segment_waves(probe, tmp_path, seed):
    """Repeated bilateral bursts and simultaneous wave relays, followed by silence."""
    path = tmp_path / "cast"
    larva = export_cast(path, seed)
    rows = []
    for tick in range(700):
        # Overlap left/right multi-spike inputs and PDM while the hold window moves.
        active = tick < 160
        rows.append([3 if active and tick % 11 == 0 else 0,
                     2 if active and tick % 13 == 0 else 0,
                     2 if active and tick % 40 < 16 else 0,
                     *([int(tick < 240)] * 9)])
    expected = python_fixture(larva, rows)
    cast = expected[:, 866:868]
    assert cast[:240].any() and cast[240:].any()
    assert cast.any(axis=0).all()
    assert larva.turn_hold.shift_events > 0
    assert expected[:, 688:842].any()
    # Each impulse reaches exactly the crossed A1–A3 channels on that tick.
    pulse = expected[:, 842:854].reshape(-1, 6, 2)
    for seg in range(3):
        np.testing.assert_array_equal(pulse[:, seg] > 0, cast[:, ::-1] > 0)
    assert not pulse[:, 3:].any()
    assert not expected[0, :842].any()
    np.testing.assert_array_equal(native_frames(probe, path, rows), expected)


def test_cast_gate_drive_before_spike_and_adaptation_after_spike(tmp_path):
    """Inspect the actual LIF input, including reset and refractory ticks."""
    from unittest.mock import patch

    source = tmp_path / "gate.cpp"
    source.write_text(r"""
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  oraclarva::MobileCast c(argv[1]);
  std::int64_t pdm;
  while (std::cin >> pdm) {
    auto f = c.Begin({0,0,pdm});
    const auto& input = c.cast_external_for_test();
    double row[] = {c.gate(), input.at(8), input.at(9), double(f.cast[0]), double(f.cast[1]),
                    c.adaptation()[0], c.adaptation()[1]};
    std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
    c.End({});
  }
}
""")
    exe = tmp_path / "gate"
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Inative",
                    "-DORACLARVA_TEST_CAST_EXTERNAL", "native/lif_core.cpp",
                    "native/mobile_cast.cpp", source, "-o", exe], cwd=ROOT, check=True)
    path = tmp_path / "cast"
    c = export_cast(path, 0).circuit
    pdm = [0, 1, 2] + [2]*30 + [0]*1800 + [2]*30
    data = subprocess.check_output([exe, path], input=" ".join(map(str, pdm)).encode())
    actual = np.frombuffer(data, dtype=np.float64).reshape(-1, 7)
    step = type(c.network).step
    inputs = []

    def record(network, external):
        inputs.append([external[8], external[9]])
        return step(network, external)

    expected = []
    with patch.object(type(c.network), "step", record):
        for i, count in enumerate(pdm):
            c.step(BilateralFieldSample(i*.001, None, None, 0., 0.),
                   {"left": 0, "right": 0, "gate": count})
            expected.append([c.cast_gate, *inputs[-1], *[f"cast:{s}" in c.last_spiked
                             for s in ("left", "right")], *c.cast_adaptation.values()])
    np.testing.assert_array_equal(actual, expected)
    gate = 0.
    adaptation = np.zeros(2)
    for count, row in zip(pdm, actual, strict=True):
        gate = gate * exp(-.001/.5) + count
        adaptation *= exp(-.001/1.)
        assert row[0] == gate
        np.testing.assert_array_equal(row[1:3], 8e-12*gate - 8e-12*adaptation)
        adaptation += row[3:5]
        np.testing.assert_array_equal(row[5:], adaptation)
    assert np.all(actual[:, 3:5].sum(axis=0) > 1)
    assert np.any(actual[:, 3] != actual[:, 4])
    assert np.all(actual[-31, 1:3] < 0) and np.all(actual[-1, 1:3] > 0)


@pytest.mark.parametrize("tonic_init_gate", [0.0, 4.5])
def test_olcast02_tonic_subtraction_parity(probe, tmp_path, tonic_init_gate):
    """OLCAST02 with tonic_tau_s > 0 matches Python spike-for-spike and current-for-current."""
    import copy
    from unittest.mock import patch
    from oraclarva.research_baseline import baseline

    base_path = tmp_path / "cast_v1"
    export_cast(base_path, 0)
    assert base_path.read_text().splitlines()[0].startswith("OLCAST01 ")

    params = copy.deepcopy(baseline()["parameters"])
    params["cast_overrides"]["cast_generator"].update(
        {
            "tonic_tau_s": 2.0,
            "tonic_fraction": 0.75,
            "tonic_init_gate": tonic_init_gate,
        }
    )

    path = tmp_path / "cast_v2"
    larva = export_cast(path, 0, parameters=params)
    assert path.read_text().splitlines()[0].startswith("OLCAST02 ")

    # 1. Full MobileCast probe frame parity (all currents, relaxation, cast spikes, LIF state, hold)
    rows = fixed_input()
    expected_frames = python_fixture(larva, rows)
    assert expected_frames[:, 866:868].any(axis=0).all()
    np.testing.assert_array_equal(native_frames(probe, path, rows), expected_frames)

    # 2. Exact cast external current, tonic trace, and spike-for-spike parity
    source = tmp_path / "gate_tonic.cpp"
    source.write_text(r"""
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  oraclarva::MobileCast c(argv[1]);
  std::int64_t left, right, pdm;
  while (std::cin >> left >> right >> pdm) {
    auto f = c.Begin({left, right, pdm});
    const auto& input = c.cast_external_for_test();
    double row[] = {c.gate(), c.tonic(), input.at(8), input.at(9),
                    double(f.cast[0]), double(f.cast[1]),
                    c.adaptation()[0], c.adaptation()[1]};
    std::cout.write(reinterpret_cast<const char*>(row), sizeof(row));
    c.End({});
  }
}
""")
    exe = tmp_path / "gate_tonic"
    subprocess.run(
        [
            "c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Inative",
            "-DORACLARVA_TEST_CAST_EXTERNAL", "native/lif_core.cpp",
            "native/mobile_cast.cpp", str(source), "-o", str(exe),
        ],
        cwd=ROOT,
        check=True,
    )

    larva2 = export_cast(path, 0, parameters=params)
    c2 = larva2.circuit
    stim = [(int(i % 41 == 0), int(i % 53 == 2), 2 * int(i % 300 < 40)) for i in range(900)]
    payload = "".join(f"{l} {r} {g}\n" for l, r, g in stim).encode()
    actual = np.frombuffer(subprocess.check_output([exe, path], input=payload), dtype=np.float64).reshape(-1, 8)

    step = type(c2.network).step
    inputs = []

    def record(network, external):
        inputs.append([external[8], external[9]])
        return step(network, external)

    expected = []
    with patch.object(type(c2.network), "step", record):
        for i, (left, right, pdm) in enumerate(stim):
            c2.step(
                BilateralFieldSample(i * 0.001, None, None, 0.0, 0.0),
                {"left": left, "right": right, "gate": pdm},
            )
            expected.append(
                [
                    c2.cast_gate,
                    c2.cast_tonic,
                    *inputs[-1],
                    *[f"cast:{s}" in c2.last_spiked for s in ("left", "right")],
                    *c2.cast_adaptation.values(),
                ]
            )
    np.testing.assert_array_equal(actual, expected)
    assert np.all(actual[:, 4:6].sum(axis=0) > 0)
    assert np.any(actual[:, 1] != 0.0)
