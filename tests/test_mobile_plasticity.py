"""Tiny deterministic Step 98 conditioning parity, no whole-brain training."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_mobile_brain import export_graph
from oraclarva.brain_sim import BrainNetwork, BrainStepper, Plasticity


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 required")
    folder = tmp_path_factory.mktemp("plastic")
    source = folder / "probe.cpp"
    source.write_text(r'''
#include "mobile_brain.hpp"
#include <iostream>
using namespace oraclarva;
template<class T> void emit(const T& x) {
  std::cout.write(reinterpret_cast<const char*>(x.data()), sizeof(x[0])*x.size());
}
int main(int argc, char** argv) {
  MobileBrain b(argv[1]);
  PlasticityConfig config{{0,1},{2,3},{4,5},{.75,.25,0.,1.}};
  if (argc == 4 && std::string(argv[2]) == "j1") {
    config.threshold = std::stod(argv[3]);
    for (auto& value : config.modulation) if (!(std::cin >> value)) return 5;
    b.Attach(config);
    auto& p = b.plasticity();
    for (int i=0; i<320; ++i) {
      p.learn = i != 255;
      b.Advance(1, {{0,10000},{4,10000},{5,10000}});
      emit(b.counts()); emit(b.ring()); emit(p.kc_trace()); emit(p.dan_trace()); emit(p.weights());
    }
    return 0;
  }
  if (argc > 2) config.modulation[0] = -1;
  try { b.Attach(config); } catch(const std::invalid_argument&) { return 3; }
  auto& p = b.plasticity();
  for (int i=0; i<4; ++i) {
    p.learn = i != 2;
    b.Advance(i == 0 ? 200 : 100, {{0,10000},{1,3900},{4,10000},{5,2300}});
    emit(b.counts()); emit(b.voltage()); emit(b.conductance()); emit(b.refractory());
    emit(b.ring()); emit(b.background_next()); emit(p.kc_trace()); emit(p.dan_trace()); emit(p.weights());
  }
  auto paired = ConditioningPlan({3,1},{2},{0},{4},Condition::Paired);
  auto punish = ConditioningPlan({3,1},{2},{0},{4},Condition::FictivePunishment);
  auto unpaired = ConditioningPlan({3,1},{2},{0},{4},Condition::Unpaired);
  if (paired.size()!=4 || paired[0].inputs[0].neuron!=1 || paired[0].inputs[2].neuron!=0 ||
      paired[0].inputs[2].rate_hz!=150 || paired[1].ticks!=10000 ||
      punish[0].inputs[2].neuron!=4 || unpaired.size()!=6 || unpaired[1].ticks!=15000 ||
      unpaired[2].inputs[0].neuron!=0 || unpaired[4].inputs[0].neuron!=2) return 4;
}
''')
    out = folder / "probe"
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "-Inative", "native/mobile_brain.cpp", "native/mobile_plasticity.cpp",
                    source, "-o", out], cwd=ROOT, check=True)
    return out


def test_depression_vs_kernel(probe, tmp_path):
    w = np.zeros((6,6))
    w[0,2:4], w[1,2:4], w[0,1], w[4,3] = [120,90],[0,50],18,-12
    net = BrainNetwork(list("abcdef"), np.ones(6), sparse.csr_matrix(w))
    path = tmp_path/"tiny"
    export_graph(path, net, 0., 0., 17)
    raw = subprocess.check_output([probe, path])
    p = Plasticity(np.array([0,1]), np.array([2,3]), np.array([4,5]),
                   np.array([[.75,.25],[0.,1.]]), eta=.002, da_threshold=8.)
    oracle = BrainStepper(p.attach(net), seed=17, plasticity=p)
    offset = 0
    for i, ticks in enumerate([200,100,100,100]):
        old = p.km.copy()
        p.learn = i != 2
        counts = oracle.advance(ticks*.1, {0:10000.,1:3900.,4:10000.,5:2300.})
        for x in (counts, *oracle.state, p.km):
            got = np.frombuffer(raw, dtype=x.dtype, count=x.size, offset=offset).reshape(x.shape)
            np.testing.assert_array_equal(got, x)
            offset += x.nbytes
        assert np.all(p.km <= old)
        if i == 2:
            np.testing.assert_array_equal(old, p.km)
    assert offset == len(raw) and np.any(p.km < p.km_initial)
    assert subprocess.run([probe, path, "invalid"]).returncode == 3


def test_matched_two_window_draw_schedule_without_stepping(tmp_path):
    """Only construct stimulus arrays, never invoke the neural kernel."""
    from track_d_controls import paired_sugar_windows

    source = tmp_path/"schedule.cpp"
    source.write_text(r'''
#include "matched_training_plan.hpp"
#include <iostream>
using namespace oraclarva;
int main() {
  for (bool omit : {false,true}) for (bool second : {false,true}) {
    for (const auto& phase : MatchedTrainingPlan({12,3,6,17,9,4}, {10,2,16,13,15,8},
                                                 {11,1,14,5}, second, omit)) {
      std::cout << phase.ticks;
      for (auto s : phase.inputs) std::cout << " " << s.neuron << " " << s.rate_hz;
      std::cout << "\n";
    }
  }
}
''')
    exe = tmp_path/"schedule"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Inative",
                    source, "-o", exe], check=True, cwd=ROOT)
    lines = iter(subprocess.check_output([exe], text=True).splitlines())
    first = {i: 150 for i in [12, 3, 6, 17, 9, 4]}
    last = {i: 150 for i in [10, 2, 16, 13, 15, 8]}
    paths = []
    for omit in (False, True):
        for second in (False, True):
            sugar = paired_sugar_windows([11, 1, 14, 5], second, omit=omit)
            groups = [(first, (0, 2000)), *sugar, (last, (7000, 9000))]
            elapsed = 0
            slots = []
            for duration in (20000, 50000, 20000, 10000):
                ticks, *values = map(int, next(lines).split())
                assert ticks == duration
                row = list(zip(values[::2], values[1::2], strict=True))
                for tick in (elapsed, elapsed+ticks-1):
                    expected = [(i, rates[i]) for rates, (start, stop) in groups
                                if start*10 <= tick < stop*10 for i in sorted(rates)]
                    assert row == expected
                slots.append([i for i, _ in row])
                elapsed += ticks
            paths.append(slots)
    assert len(list(lines)) == 0
    assert all(path == paths[0] for path in paths)
    assert list(map(len, paths[0])) == [10, 0, 10, 0]


@pytest.mark.parametrize("threshold", [1., 8.])
def test_j1_spike_delivery_precedes_depression_and_trace_decay(probe, tmp_path, threshold):
    """Use the Step 98 j1 DAN coefficients with prescribed synchronous stimulation."""
    # MBON-j1 15421363, 3299214 are columns 15 and 23 of the 48-MBON export.
    modulation = np.array([[27/65, 38/65], [53/90, 37/90]])
    cfg = ROOT / "data/local/conditioning98/android-dual/seed0/training.cfg"
    if cfg.exists():
        rows = cfg.read_text().splitlines()
        assert np.array(rows[2].split()[1:], int)[[15, 23]].tolist() == [1889, 196]
        np.testing.assert_array_equal(np.loadtxt(rows[8:])[:, [15, 23]][[8, 13]], modulation)
    w = np.zeros((6, 6))
    w[0, 2:4] = [120., 90.]
    net = BrainNetwork(list("abcdef"), np.ones(6), sparse.csr_matrix(w))
    graph = tmp_path / "j1"
    export_graph(graph, net, 0., 0., 17)
    raw = subprocess.check_output([probe, graph, "j1", str(threshold)],
                                  input=" ".join(map(str, modulation.flat)).encode())
    p = Plasticity(np.array([0,1]), np.array([2,3]), np.array([4,5]), modulation,
                   eta=.002, da_threshold=threshold)
    brain = BrainStepper(p.attach(net), seed=17, plasticity=p)
    offset = 0
    crossing = None
    spike_number = 0
    for tick in range(320):
        p.learn = tick != 255
        before = p.km.copy()
        kc, dan = (trace.copy() for trace in brain.state[-2:])
        counts = brain.advance(.1, {0:10000., 4:10000., 5:10000.})
        ring = brain.state[3]
        for x in (counts, ring, *brain.state[-2:], p.km):
            got = np.frombuffer(raw, dtype=x.dtype, count=x.size, offset=offset).reshape(x.shape)
            np.testing.assert_array_equal(got, x)
            offset += x.nbytes
        assert counts[0] == counts[4] == counts[5]
        if counts[0]:
            spike_number += 1
            np.testing.assert_array_equal(ring[tick % brain.delay, 2:4], before[0])
        kc += counts[:2]
        dan += counts[4:]
        np.testing.assert_array_equal(brain.state[-2], kc * np.exp(-.1/500))
        np.testing.assert_array_equal(brain.state[-1], dan * np.exp(-.1/300))
        if not p.learn or dan.max() <= threshold:
            np.testing.assert_array_equal(p.km, before)
        elif crossing is None:
            crossing = tick
            assert spike_number == (2 if threshold == 1. else 9)
            assert counts[0] and np.all(p.km[0] < before[0])
            assert p.km[0,0]/before[0,0] < p.km[0,1]/before[0,1]
        if tick == 256:
            assert np.all(p.km[0] < before[0])
    assert crossing is not None and offset == len(raw)
