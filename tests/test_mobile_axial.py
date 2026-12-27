"""Step 98 bridge currents and the axial circuit on a fixed sensory fixture."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


@pytest.mark.parametrize("shared", [False, True])
def test_bridge_on_research_circuit(tmp_path, shared):
    pytest.importorskip("mujoco")
    from export_mobile_axial import export_axial
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17")
    larva, labels = export_axial(tmp_path / "graph", shared_pair1_sez=shared)
    p = larva.protocol
    n = len(p.labels)
    assert n == 344
    exe = tmp_path / "probe"
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
                    "native/lif_core.cpp", "native/mobile_axial_probe.cpp", "-o", exe],
                   check=True, cwd=ROOT)
    counts = [(0, 0, 0)] + [(0, 4, 0)] * 7 + [(0, 0, 2)] * 6 + [(4, 0, 0)] * 8 + [(0, 0, 0)] * 35
    raw = subprocess.run([exe, tmp_path / "graph"], check=True, capture_output=True,
                         input="".join("%d %d %d\n" % row for row in counts).encode()).stdout
    result = np.frombuffer(raw, dtype=np.float64).reshape(len(counts), 3, n)
    for i, row in enumerate(counts):
        t = i * .001
        p.step(t, larva.transducer.sample(t), anterior_touch=False, posterior_touch=False,
               local_tension_drive={f"A{k}": 0. for k in range(1, 7)},
               descending_spikes=dict(zip(labels, row, strict=True)))
        net = p.network
        np.testing.assert_array_equal(result[i], (net.voltage_v, net.excitatory_current_a,
                                                  net.inhibitory_current_a))
    assert all(p.spike_counts[k] > 0 for k in labels)
    assert p.pair1_gate > 0
    if shared:
        assert p.spike_counts["descending:Pair1"] == 0
        from shared_pair_clock import clock, transform
        export_axial(tmp_path / "original")
        axial = (tmp_path / "original").read_text()
        bridge = (tmp_path / "original.bridge").read_text()
        assert (tmp_path / "graph").read_text() == transform(axial, True)
        assert (tmp_path / "graph.bridge").read_text() == clock(bridge, axial)
        assert (tmp_path / "graph.feedback").read_bytes() == (tmp_path / "original.feedback").read_bytes()


def test_proprioception_on_asymmetric_wall_fixture(tmp_path):
    pytest.importorskip("mujoco")
    from export_mobile_axial import export_axial
    from oraclarva.body3d import Vec3
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17")
    larva, labels = export_axial(tmp_path / "graph")
    p = larva.protocol
    exe = tmp_path / "probe"
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
                    "native/lif_core.cpp", "native/mobile_axial_probe.cpp", "-o", exe],
                   check=True, cwd=ROOT)
    xyz = larva.body.mujoco.node_positions_m()
    frames, expected = [], []
    for i in range(70):
        # Synthetic deformation input to the isolated transducer, never applied as a force.
        pos = xyz.copy()
        pos[:, 0] *= 1. - .01 * min(i, max(0, 30-i))
        pos[6, 1] += 2e-6 * min(i, max(0, 40-i))
        tension = [.0005 if i < 3 else .6] * 6
        counts = [4 if 32 <= i < 39 else 0, 0, 0]
        frames.append(" ".join(map(str, [*counts, *pos.ravel(), *tension])))
        for particle, coordinates in zip(larva.body.particles, pos, strict=True):
            particle.position = Vec3(*map(float, coordinates))
        t = i * .001
        p.step(t, larva.transducer.sample(t), anterior_touch=False, posterior_touch=False,
               local_tension_drive={f"A{k+1}": v for k, v in enumerate(tension)},
               descending_spikes=dict(zip(labels, counts, strict=True)))
        net = p.network
        expected.append(np.array([net.voltage_v, net.excitatory_current_a, net.inhibitory_current_a]))
    raw = subprocess.check_output([exe, tmp_path / "graph", "--feedback"],
                                  input=("\n".join(frames)+"\n").encode())
    assert p.spike_counts["mechanosensory:shortening:A2"] > 0
    assert p.spike_counts["mechanosensory:recovery:A1"] > 0
    np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.float64).reshape(np.shape(expected)), expected)


def test_feedback_direct_currents_at_pair_and_tension_limits(tmp_path):
    """Compare pre-LIF currents with prescribed spikes and no physics steps."""
    from unittest.mock import patch
    pytest.importorskip("mujoco")
    from export_mobile_axial import export_axial
    from oraclarva.body3d import Vec3

    source = tmp_path/"feedback.cpp"
    source.write_text(r"""
#include "mobile_feedback.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  oraclarva::MobileFeedback feedback(argv[1]);
  std::array<std::size_t,8> ids{};
  for (auto& id : ids) if (!(std::cin >> id)) return 3;
  double pair;
  while (std::cin >> pair) {
    oraclarva::MobileFeedback::Pose x{};
    oraclarva::MobileFeedback::Segments tension{};
    for (auto& v : x) if (!(std::cin >> v)) return 4;
    for (auto& v : tension) if (!(std::cin >> v)) return 5;
    std::map<std::size_t,double> currents;
    unsigned mask;
    if (!(std::cin >> mask)) return 6;
    feedback.Sample(x,tension,.001,pair,currents);
    std::vector<std::size_t> spikes;
    for (std::size_t i=0; i<ids.size(); ++i)
      if (mask & (1u<<i)) spikes.push_back(ids[i]);
    feedback.Adapt(spikes);
    for (auto id : ids) {
      const double value=currents[id];
      std::cout.write(reinterpret_cast<const char*>(&value),sizeof(value));
    }
  }
}
""")
    exe = tmp_path/"feedback"
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Werror", "-ffp-contract=off",
                    "-Inative", source, "-o", exe], cwd=ROOT, check=True)
    larva, _ = export_axial(tmp_path/"graph")
    protocol = larva.protocol
    ids = [protocol.index_by_id["mechanosensory:"+kind+":A"+str(i)]
           for kind, segments in (("shortening", range(1, 7)), ("recovery", (1, 6))) for i in segments]
    frames = [" ".join(map(str, ids))]
    xyz = larva.body.mujoco.node_positions_m()
    gain = protocol.parameters["local_tension_gate_gain"]
    threshold = 1./gain
    peak = protocol.parameters["sensory_maximum_current_a"]
    boundary = [-threshold, 0., threshold/2, np.nextafter(threshold, 0.),
                threshold, np.nextafter(threshold, 1.)]
    saturated = [threshold]*6
    # Bracket one after the Python gate decay using adjacent binary64 inputs. This is
    # a constructed boundary input, not an observed Pair1 trajectory.
    from math import exp
    decay = exp(-.001/protocol.parameters["pair1_gate_tau_s"])
    unit_pair = 1./decay
    if unit_pair*decay >= 1.:
        unit_pair = np.nextafter(unit_pair, 0.)
    upper = np.nextafter(unit_pair, 2.)
    assert unit_pair*decay < 1. <= upper*decay
    expected = []
    samples = [
            (1., 0., saturated), (.95, 0., boundary), (1., 0., saturated),
            (.95, .5, saturated), (1., .5, saturated),
            (.95, 1., saturated), (1., 1., saturated),
            (.95, unit_pair, saturated), (1., unit_pair, saturated),
            (.95, upper, saturated), (1., upper, saturated)]
    # A2 shortening and A6 recovery fire again 20 ms after the common burst.
    # Ramp length on both sides of each recovery onset to saturate rate drive.
    base = len(samples)
    masks = {base: 255, base+20: (1 << 1) | (1 << 7)}
    for elapsed in range(4858):
        scale = .95 if elapsed >= 4800 or elapsed == 1 else 1.
        pair = 0.
        for onset, gate in ((4395, 0.), (4415, upper)):
            if onset-2 <= elapsed <= onset:
                scale = (.90, .95, 1.)[elapsed-onset+2]
                pair = gate
        samples.append((scale, pair, saturated))
    for i, (scale, pair, tension) in enumerate(samples):
        pos = xyz.copy()
        pos[:, 0] *= scale
        for particle, point in zip(larva.body.particles, pos, strict=True):
            particle.position = Vec3(*map(float, point))
        protocol.pair1_gate = pair
        t = i*.001
        drive = {f"A{j+1}": v for j, v in enumerate(tension)}
        state = larva.transducer.sample(t)
        mask = masks.get(i, 0)
        if i <= base + 20:
            protocol.network.step_index = i  # No LIF integration between samples.
            spikes = tuple(sensor for k, sensor in enumerate(ids) if mask & (1 << k))
            with patch.object(type(protocol.network), "step", return_value=spikes) as step:
                protocol.step(t, state, posterior_touch=False, anterior_touch=False,
                              local_tension_drive=drive)
                values = step.call_args.args[0]
        else:
            values = protocol._sensory_external(t, state, False, False, drive)
        expected.append([values.get(sensor, 0.) for sensor in ids])
        # StepWithFeedback samples the already-decayed Pair1 gate.
        frames.append(" ".join(map(str, [protocol.pair1_gate, *pos.ravel(), *tension, mask])))
    raw = subprocess.check_output([exe, tmp_path/"graph.feedback"],
                                  input=("\n".join(frames)+"\n").encode())
    observed = np.frombuffer(raw, dtype="<f8").reshape(-1, 8)
    np.testing.assert_array_equal(observed, expected)
    assert not observed[0, :6].any()
    np.testing.assert_array_equal(observed[1, :6], [0., 0., peak/2, np.nextafter(threshold, 0.)*gain*peak, peak, peak])
    assert observed[2, 6] == peak and observed[2, 7] == 0
    assert 0 < observed[4, 7] < observed[4, 6] < peak
    assert np.all(observed[7, :6] == (1.-unit_pair*decay)*peak)
    assert 0 < observed[8, 6] < peak and observed[8, 7] < peak
    assert not observed[9].any()
    assert observed[10, 6] == 0 and observed[10, 7] == peak

    for k, onset in enumerate((4836, 4856, 4836, 4836, 4836, 4836, 4395, 4415)):
        assert np.flatnonzero(observed[base+1:, k])[0] + 1 == onset


@pytest.mark.parametrize("odor", [False, True])
def test_pdm_tonic_current_before_lif(tmp_path, odor):
    """Record SEZ-DN1 subtraction before threshold/reset can hide a difference."""
    pytest.importorskip("mujoco")
    from unittest.mock import patch
    from export_mobile_axial import export_axial

    larva, labels = export_axial(tmp_path / "graph")
    p = larva.protocol
    target = p.index_by_id[labels[2]]
    assert labels[2] == "descending:SEZ-DN1" and target == 43
    # Link a recording LIF sink in place of lif_core.cpp. Both sides run their
    # actual bridge update, without integrating voltage or moving the body.
    source = tmp_path / "tonic.cpp"
    source.write_text(r"""
#include "mobile_axial.hpp"
#include "mobile_brain.hpp"
#include <iostream>
namespace oraclarva {
SparseLIFNetwork::SparseLIFNetwork(std::size_t n, std::vector<Synapse>, LIFConfig c)
    : neuron_count_(n), config_(c), excitatory_current_a_(n) {}
void SparseLIFNetwork::AddExcitatoryImpulse(std::size_t id, double a) {
  excitatory_current_a_.at(id) += a;
}
std::vector<std::size_t> SparseLIFNetwork::Step(const std::map<std::size_t,double>& ext) {
  double row[] = {excitatory_current_a_.at(43), ext.at(43)};
  std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
  excitatory_current_a_.at(43) = 0;
  return {};
}
}
int main(int argc, char** argv) {
  if (argc!=2 && argc!=4) return 2;
  oraclarva::ParityFixture graph;
  if (!(std::cin >> graph.neuron_count >> graph.config.dt_s >> graph.config.tau_exc_s)) return 3;
  oraclarva::MobileAxial axial(graph, argv[1]);
  if (argc==4) {
    oraclarva::MobileOdorLoop loop(argv[2],argv[3]);
    double left,right;
    while (std::cin >> left >> right) {
      const auto c = loop.Advance(left,right);
      const auto& spikes = loop.brain().counts();
      double row[] = {double(spikes[2]+spikes[3]), double(c[4])};
      std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
      axial.Step({c[2],c[3],c[4]});
    }
    return 0;
  }
  std::int64_t pdm;
  while (std::cin >> pdm) axial.Step({0,0,pdm});
}
""")
    exe = tmp_path / "tonic"
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Inative",
                    source, "native/mobile_brain.cpp", "-o", exe], cwd=ROOT, check=True)
    net = p.network
    dt = net.config.dt_s
    tau_steps = round(p.parameters["sez_dn1_tonic_tau_s"] / dt)
    assert tau_steps == 2000
    counts = [0, 1] + [0] * tau_steps + [2, 1, 0]
    header = f"{len(p.labels)} {dt} {net.config.tau_exc_s}\n"
    command = [exe, tmp_path / "graph.bridge"]
    plan = " ".join(map(str, counts))
    if odor:
        from types import SimpleNamespace
        from scipy.sparse import csr_matrix
        from oraclarva.brain_sim import BrainNetwork, BrainStepper
        from export_mobile_brain import export_graph, export_channels
        from run_brain_odor_navigation import BrainLoop

        brain = BrainNetwork(list("abcd"), np.ones(4), csr_matrix([
            [0., 0., 180., 0.], [0., 0., 0., 180.], [0.]*4, [0.]*4]))
        ctx = SimpleNamespace(
            state={"odor_left": np.array([0]), "odor_right": np.array([1])},
            groups={"PDM-DN": np.array([2, 3]), "MDN": np.array([0]),
                    "dVNC_to_A8_A9": np.array([1])},
            stepper=lambda seed: BrainStepper(brain, seed=seed, background_hz=265.,
                                              background_weight_mv=6.))
        steer = {"left": np.array([0]), "right": np.array([1])}
        kw = dict(beta=1., tau_s=1., inhibition_scale=.05)
        export_graph(tmp_path/"brain", brain, 265., 6., 0)
        export_channels(tmp_path/"channels", ctx, steer,
                        dict(transducer_hz=48000., transducer_kw=kw), 0)
        command.extend([tmp_path/"brain", tmp_path/"channels"])
        oracle = BrainLoop(ctx, 0, steer, 150., labels, 48000., kw)
        samples = [(.5,.5)]*3 + [(1.,1.)]*15 + [(.1,.1)]*12 + [(1.,.5)]*24
        plan = "".join(f"{l} {r}\n" for l, r in samples)
        counts, relays = [], []
        for i, (l, r) in enumerate(samples):
            relay = oracle.descending(i*dt, dt, SimpleNamespace(left_intensity=l, right_intensity=r))
            relays.append(relay)
            counts.append(relay.get(labels[2], 0))
            assert oracle.steering().get("gate", 0) == counts[-1]
    raw = subprocess.check_output(command, input=(header + plan).encode())
    observed = np.frombuffer(raw, dtype=np.float64).reshape(-1, 4 if odor else 2)
    if odor:
        emitted, delivered = observed[:, :2].T
        np.testing.assert_array_equal(emitted, oracle.pdm_per_ms)
        np.testing.assert_array_equal(delivered, counts)
        np.testing.assert_array_equal(delivered[1:], emitted[:-1])
        assert delivered[0] == 0 and delivered.max() == 2
        observed = observed[:, 2:]
    expected = []

    def record(network, external):
        expected.append((network.excitatory_current_a[target], external[target]))
        network.excitatory_current_a[target] = 0.
        network.step_index += 1
        return ()

    tension = dict.fromkeys((f"A{i}" for i in range(1, 7)), 0.)
    with patch.object(type(net), "step", record):
        for i, count in enumerate(counts):
            t = i * dt
            p.step(t, larva.transducer.sample(t), anterior_touch=False, posterior_touch=False,
                   local_tension_drive=tension, descending_spikes=relays[i] if odor else {labels[2]: count})
    np.testing.assert_array_equal(observed, expected)
    if odor:
        first = np.flatnonzero(emitted)[0]
        assert not observed[:first+1].any()
        assert observed[first+1, 0] > 0 > observed[first+1, 1]
        return
    np.testing.assert_array_equal(observed[:2], [[0., 0.], [9e-10, -4.5e-12]])
    assert np.all(np.diff(observed[1:2+tau_steps, 1]) > 0)
    assert observed[1+tau_steps, 1] / observed[1, 1] == pytest.approx(np.exp(-1), abs=1e-13)
    assert observed[-3, 1] < 2 * observed[1, 1]
    assert observed[-2, 1] < observed[-1, 1] < observed[-3, 1]


def test_forward_assets_without_stepping(tmp_path):
    """Read the actual native channel and axial loaders, without calling Advance or Step."""
    from export_mobile_brain import context, DEFAULT, export_graph
    from export_mobile_axial import export_axial

    local = ROOT/"data/local"
    folders = [local/f"research98/seed{i}" for i in range(6)]
    folders += [local/f"conditioning98/{name}/seed0" for name in ("android", "android-dual")]
    if not DEFAULT.exists() or not all((d/"brain.orn").exists() for d in folders):
        pytest.skip("requires six Step 98 bundles and Android conditioning inputs")
    pytest.importorskip("mujoco")
    ctx, params = context(DEFAULT)
    group = ctx.groups["dVNC_to_A8_A9"]
    assert len(set(group)) == len(group) == 29 and not set(group).intersection(ctx.groups["MDN"])
    larva, labels = export_axial(tmp_path/"ref")
    p = larva.protocol
    assert labels[1] == "premotor:A27h:A6" and p.index_by_id[labels[1]] == 18
    source = tmp_path/"forward.cpp"
    source.write_text(r"""
#include "mobile_axial.hpp"
#include "mobile_brain.hpp"
#include <iostream>
#include <iomanip>
int main(int argc, char** argv) {
  if (argc!=3) return 2;
  std::string path(argv[1]);
  oraclarva::MobileOdorLoop odor(path+"/brain.olb",path+"/"+argv[2]);
  oraclarva::MobileAxial axial(oraclarva::LoadParityFixture(path+"/axial"),path+"/axial.bridge");
  for (auto id: odor.forward_group_for_test()) std::cout << id << " ";
  const auto& input = axial.forward_input_for_test();
  std::cout << "\n" << input.index << " " << std::setprecision(17) << input.current << "\n";
  for (auto id: axial.forward_ids()) std::cout << id << " ";
  std::cout << "\n";
  for (auto& row : axial.network().outgoing_for_test()) for (auto& s : row)
    if (s.post==input.index || s.pre==input.index)
      std::cout << s.pre << " " << s.post << " " << s.current_a << " "
                << s.inhibitory << " " << s.delay_steps << "\n";
}
""")
    exe = tmp_path/"forward"
    subprocess.run(["c++", "-std=c++17", "-Inative", "-DORACLARVA_TEST_FORWARD_LAYOUT",
                    "-DORACLARVA_TEST_THORACIC_LAYOUT", "native/mobile_brain.cpp",
                    "native/lif_core.cpp", source, "-o", exe], check=True, cwd=ROOT)
    edges = [(s.pre, s.post, s.current_a, int(s.kind == "inhibitory"), s.delay_steps)
             for row in p.network.outgoing for s in row if 18 in (s.pre, s.post)]
    assert (43, 18, 4e-9, 1, 0) in edges and (3, 18, 4e-9, 1, 0) in edges
    assert (18, 24, 1.8e-9, 0, 50) in edges and (10, 18, 1.8e-9, 0, 600) in edges
    for folder in folders:
        seed = int(folder.name[-1])
        net = ctx.network(seed)
        assert np.count_nonzero(net.signs[group] < 0) == (7, 11, 10, 12, 8, 11)[seed]
        assert net.weights[group].nnz == 448
        export_graph(tmp_path/"expected.olb", net, ctx.background_hz, ctx.background_mv, seed)
        assert (tmp_path/"expected.olb").read_bytes() == (folder/"brain.olb").read_bytes()
        for name in (("brain.orn", "brain_b.orn") if folder == folders[-1] else ("brain.orn",)):
            ids, bridge, forward, *rows = subprocess.check_output([exe, folder, name], text=True).splitlines()
            np.testing.assert_array_equal(list(map(int, ids.split())), group)
            assert list(map(float, bridge.split())) == [18, params["forward_current_a"]] == [18, 1.5e-10]
            assert list(map(int, forward.split())) == [p.index_by_id[f"premotor:A27h:A{i}"]
                                                      for i in range(1, 7)]
            assert [tuple(map(float, row.split())) for row in rows] == edges
