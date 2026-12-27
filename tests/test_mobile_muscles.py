"""Step 98 network spike → delayed activation and thoracic motor parity."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_mobile_muscles import export_muscles  # noqa: E402


def test_motor_history_and_thoracic_relay(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    exe = tmp_path/"muscles"
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "native/lif_core.cpp", "native/mobile_muscles.cpp",
                    "native/mobile_muscles_probe.cpp", "-o", exe], cwd=ROOT, check=True)
    larva = export_muscles(tmp_path)
    p, th = larva.protocol, larva.thoracic
    a1 = next(m.source_node_id for m in p.projection.mappings if m.segment_id == "A1")
    ids = list(larva.body.mujoco._act_index)
    expected, commands = [], []
    for k in range(610):
        # Isolated motor fixture. Stimulate a copy of the actual Python axial graph.
        t = k*.001
        if k == 0:
            for source in (*p.projection.source_node_ids, "premotor:A27h:A1"):
                p.network.excitatory_current_a[p.index_by_id[source]] = 1e-8
        if k in (20, 30, 40):
            source = {20:"GDL",30:"Ifb-Bwd",40:"Canon-A18g"}[k]
            p.network.excitatory_current_a[p.index_by_id[f"inhibitory:{source}:A2"]] = 1e-8
        crossed = {("A1","left"):7.,("A6","right"):3.} if k == 4 else {}
        frame = p.step(t, larva.transducer.sample(t), anterior_touch=False, posterior_touch=False,
                       local_tension_drive={f"A{i}":0. for i in range(1,7)},
                       side_relaxation_impulse_by_channel=crossed,
                       side_relaxation_tau_s=larva.config["parameters"]["contralateral_relaxation_tau_s"])
        model = p.activation_model
        frame, _, times, _ = larva.posterior_history.advance(
            frame, model.last_applied_source, model.last_applied_spike_s, p.last_force_trace_by_source)
        currents = {a1:1.e-8} if k == 1 else {}
        extra = {th.labels[0]:1.e-8} if k == 10 else {}
        thorax = th.step(t,currents,{s:p.side_relaxation_drive.get(("A1",s),0.)
                                    for s in ("left","right")},
                         a27h_a1_spiked="premotor:A27h:A1" in p.last_spiked_labels,
                         extra_current_by_source=extra)
        levels = {**frame.activations,**thorax,**larva.posterior_history.a7}
        stamps = {**times,**th.activation_model.last_applied_spike_s,**larva.posterior_history.a7_spikes}
        gain = larva.axial_config["named_fiber_body_coupling"]["active_tension_gain_model_units"]
        tension, bilateral = [], []
        for n in range(1,7):
            group = larva.axial.axial_fiber_ids_by_segment[f"A{n}"]
            sides = [[gain*levels[f]/gain for f in group if f.split(":")[1]==side]
                     for side in ("left","right")]
            tension.append(min(sum(values)/len(values) for values in sides))
            for side in ("left","right"):
                selected = [levels[f] for f in group if f.split(":")[1]==side]
                total = 0.
                for level in selected:
                    total += level
                bilateral.append(total/len(selected))
        expected.append([*(levels[i] for i in ids),
                         *(frame.activations[m.fiber_id] for m in p.projection.mappings),
                         *(-1 if stamps[i] is None else round(stamps[i]*1000) for i in ids),
                         *tension, *bilateral, *(int(f"T{j}" in th.last_premotor_segments) for j in range(1,4))])
        spikes = [p.index_by_id[s] for s in p.last_spiked_labels]
        row = [len(spikes),*spikes,*[crossed.get((f"A{n}",s),0.) for n in range(1,7)
                                      for s in ("left","right")],p.index_by_id[a1],
               currents.get(a1,0.),extra.get(th.labels[0],0.)]
        commands.append(" ".join(map(str,row)))
    raw = subprocess.check_output([exe,tmp_path],input=("\n".join(commands)+"\n").encode())
    values = np.frombuffer(raw,dtype="<f8").reshape(len(expected),-1)
    np.testing.assert_array_equal(values,expected)
    for segment, first in (("A7",1),("A6",369),("T1",11),("T2",2)):
        indices = [i for i,name in enumerate(ids) if name.startswith(segment+":")]
        assert np.where(values[:,indices].max(1)>0)[0][0] == first
    assert th.spike_count > 2


def test_thoracic_parallel_synapses_survive_runtime_loading(tmp_path):
    """Inspect actual adjacency after construction, without stepping either model."""
    from collections import Counter
    from export_research_bundle import seal, verify

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    source = tmp_path/"layout.cpp"
    source.write_text(r"""
#include "mobile_muscles.hpp"
#include <iomanip>
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  oraclarva::MobileMuscles model(argv[1]);
  std::cout << std::setprecision(17);
  for (const auto& row : model.thoracic_edges_for_test())
    for (const auto& s : row)
      std::cout << s.pre << ' ' << s.post << ' ' << s.current_a << ' '
                << s.inhibitory << ' ' << s.delay_steps << '\n';
}
""")
    exe = tmp_path/"layout"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-DORACLARVA_TEST_THORACIC_LAYOUT", "-Inative", "native/lif_core.cpp",
                    "native/mobile_muscles.cpp", source, "-o", exe], cwd=ROOT, check=True)
    folder = tmp_path/"bundle"
    larva = export_muscles(folder)
    python_edges = [(s.pre, s.post, s.current_a, s.kind == "inhibitory", s.delay_steps)
                    for row in larva.thoracic.network.outgoing for s in row]
    multiplicity = Counter(python_edges)
    assert Counter(multiplicity.values()) == {1: 129, 2: 24}
    assert Counter(k[0] for k, v in multiplicity.items() if v == 2) == {151: 8, 152: 8, 153: 8}

    def loaded():
        lines = subprocess.check_output([exe, folder], text=True).splitlines()
        return [(int(a), int(b), float(c), bool(int(d)), int(e))
                for a, b, c, d, e in (line.split() for line in lines)]

    assert loaded() == python_edges
    seal(folder, 0, ["thoracic.lif", "muscles.map"])
    verify(folder)
    graph = folder/"thoracic.lif"
    lines = graph.read_text().splitlines(keepends=True)
    graph.write_text("".join(dict.fromkeys(lines)))
    # The generic loader supports alternative topologies. A sealed baseline must
    # still reject the different bytes, even with the same 154 neuron identities.
    assert loaded() == list(multiplicity)
    with pytest.raises(ValueError, match="thoracic.lif"):
        verify(folder)


def test_excitation_candidate_both_pool_headers_and_native_readback(tmp_path, monkeypatch):
    """Export only. No spikes, body steps, or changes to existing research bundles."""
    import export_mobile_muscles as exporter
    import hashlib
    import json

    cpp = tmp_path/"pool.cpp"
    cpp.write_text(r"""
#include "mobile_muscles.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  oraclarva::MobileMuscles m(argv[1]);
  for (double v : m.event_excitation_for_test()) std::cout << v << ' ';
  for (double v : m.event_target_for_test()) std::cout << v << ' ';
}
""")
    exe = tmp_path/"pool"
    subprocess.run(["c++", "-std=c++17", "-D__ANDROID__", "-DORACLARVA_TEST_THORACIC_LAYOUT",
                    "-Inative", "-Wall", "-Wextra", "-Werror", "native/lif_core.cpp",
                    "native/mobile_muscles.cpp", cpp, "-o", exe], check=True, cwd=ROOT)

    def read(folder):
        return list(map(float, subprocess.check_output([exe, folder], text=True).split()))

    make = exporter.make_larva
    baseline, candidate = tmp_path/"baseline", tmp_path/"candidate"
    original = exporter.export_muscles(baseline)

    def with_candidate(args):
        params = dict(args.get("axial_params") or {}, muscle_event_excitation=150.)
        return make(dict(args, axial_params=params))

    monkeypatch.setattr(exporter, "make_larva", with_candidate)
    changed = exporter.export_muscles(candidate)
    for model, folder, value in ((original, baseline, 1500.), (changed, candidate, 150.)):
        pools = (model.protocol, model.thoracic)
        assert [p.activation_model.event_excitation for p in pools] == [value, value]
        assert read(folder) == [value, value, 1., 1.]
    old, new = [(folder/"muscles.map").read_bytes().splitlines(keepends=True)
                for folder in (baseline, candidate)]
    differences = [(i, a, b) for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
    assert differences == [(71, b"348 1500.0 1.0\n", b"348 150.0 1.0\n"),
                           (420, b"174 1500.0 1.0\n", b"174 150.0 1.0\n")]
    assert (baseline/"thoracic.lif").read_bytes() == (candidate/"thoracic.lif").read_bytes()
    for name in ("research98/seed0", "conditioning98/android/seed0", "conditioning98/android-dual/seed0"):
        manifest = ROOT/"data/local"/name/"manifest.json"
        if manifest.exists():
            digest = json.loads(manifest.read_text())["files"]["muscles.map"]
            assert hashlib.sha256(b"".join(old)).hexdigest() == digest
            assert hashlib.sha256(b"".join(new)).hexdigest() != digest

    # Each pool is independently read. A single edited header is a different condition.
    new[420] = old[420]
    (candidate/"muscles.map").write_bytes(b"".join(new))
    assert read(candidate) == [150., 1500., 1., 1.]


def test_actual_actuator_identity_and_a3_hold_fanout(tmp_path):
    """Read the sealed layout and native constructor outputs, never advance a model."""
    import json
    import xml.etree.ElementTree as ET
    from export_research_bundle import verify
    from export_android_conditioning import verify_training

    local = ROOT/"data/local"
    folders = [local/f"research98/seed{i}" for i in range(6)]
    dual = local/"conditioning98/android-dual/seed0"
    if not all((f/"manifest.json").is_file() for f in [*folders, dual]):
        pytest.skip("requires six research bundles and dual Android bundle")
    source = tmp_path/"inspect.cpp"
    source.write_text(r"""
#include "mobile_cast.hpp"
#include "mobile_muscles.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  oraclarva::MobileMuscles muscles(argv[1]);
  oraclarva::MobileCast cast(std::string(argv[1])+"/cast");
  for (int motor : muscles.motor_ids()) std::cout << motor << ' ';
  std::cout << '\n';
  for (int side : {10,11}) {
    for (auto motor : cast.hold_targets_for_test()[side]) std::cout << motor << ' ';
    std::cout << '\n';
  }
}
""")
    exe = tmp_path/"inspect"
    subprocess.run(["c++", "-std=c++17", "-D__ANDROID__", "-DORACLARVA_TEST_MOTOR_LAYOUT",
                    "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Inative",
                    "native/lif_core.cpp", "native/mobile_cast.cpp", "native/mobile_muscles.cpp",
                    source, "-o", exe], cwd=ROOT, check=True)
    larva = export_muscles(tmp_path/"reference")
    p, th = larva.protocol, larva.thoracic
    index = larva.body.mujoco._act_index
    by_fiber = {m.fiber_id: p.index_by_id[m.source_node_id] for m in p.projection.mappings}
    by_fiber.update({m.fiber_id: len(p.labels)+th.index[m.source_node_id] for m in th.projection.mappings})
    ordered = sorted(index, key=index.get)
    assert [index[k] for k in ordered] == list(range(460))
    expected = [by_fiber["A6"+k[2:] if k.startswith("A7:") else k] for k in ordered]
    targets = [[p.index_by_id[k] for k in larva.turn_hold.sources["A3", side]]
               for side in ("left", "right")]
    for folder in [*folders, dual]:
        (verify_training if folder == dual else verify)(folder)
        names = [row.split() for row in (folder/"body.params").read_text().splitlines()[3:]]
        assert [k for k, _ in names] == ordered
        xml = ET.parse(folder/"body.xml").find("actuator")
        assert [a.get("name") for a in xml[:460]] == [name for _, name in names]
        rows = subprocess.check_output([exe, folder], text=True).splitlines()
        assert [list(map(int, row.split())) for row in rows] == [expected, *targets]

    detail = local/"l1em_public_connectome/runs/control/mujoco_v1/matched_hold_cut98/history/regions/forces/saturation.json"
    for side, neurons, indices, key in (
            ("left", targets[0], [92, 95, 97, 98, 109, 113], "2-AB-B+--1"),
            ("right", targets[1], [115, 118, 120, 121, 132, 136], "3-AB-B+-1")):
        assert len(set(neurons)) == 6
        assert [expected.count(m) for m in neurons] == [1, 1, 1, 0, 1, 2]
        assert [i for i, m in enumerate(expected) if m in neurons] == indices
        assert all(ordered[i].startswith("A3:"+side+":") for i in indices)
        if detail.is_file():
            assert json.loads(detail.read_text())[key]["actuators"] == indices
