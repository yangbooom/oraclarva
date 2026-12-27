"""Compare native schedules to Python resume() with the neural kernel replaced by a recorder."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import matched_retention as retention

STATE = dict(odor_a=[12,3,6,17,9,4], odor_b=[10,2,16,13,15,8], sugar=[11,1,14,5])


def test_retention_plan_without_neural_steps(tmp_path, monkeypatch):
    source = tmp_path/"plan.cpp"
    source.write_text(r'''
#include "matched_retention_plan.hpp"
#include <iostream>
using namespace oraclarva;
int main() {
  ConditioningInput input{};
  input.odor_a={12,3,6,17,9,4}; input.odor_b={10,2,16,13,15,8}; input.sugar={11,1,14,5};
  input.condition=Condition::Paired;
  for (input.seed=0; input.seed<6; ++input.seed)
    for (bool ab : {true,false}) for (bool reward_a : {true,false}) {
      input.reward_a=reward_a;
      for (const auto& stage : MatchedRetentionPlan(input, ab ? "AB" : "BA")) {
        for (unsigned i=0; i<stage.cycles; ++i) {
          std::cout << stage.restore << " " << stage.save << " " << stage.first_seed+i;
          for (const auto& phase : stage.phases) {
            std::cout << " | " << phase.ticks;
            for (auto item : phase.inputs) std::cout << " " << item.neuron << " " << item.rate_hz;
          }
          std::cout << "\n";
        }
      }
    }
  try { MatchedRetentionPlan(input,"AB"); return 2; } catch(const std::invalid_argument&) {}
  input.seed=0;
  try { MatchedRetentionPlan(input,"AA"); return 3; } catch(const std::invalid_argument&) {}
  input.condition=Condition::LearningOff;
  try { MatchedRetentionPlan(input,"AB"); return 4; } catch(const std::invalid_argument&) {}
}
''')
    exe = tmp_path/"plan"
    subprocess.run(["c++","-std=c++17","-Wall","-Werror","-Inative",source,"-o",exe],
                   cwd=ROOT, check=True)
    lines = iter(subprocess.check_output([exe], text=True).splitlines())
    records = {}

    def restore(seed, order, group, *args):
        records[seed, order, group] = []
        return SimpleNamespace(km=np.array([0]), km_initial=np.array([-1])), (seed,order,group), "graph"

    def record(key, ms, *, seed, plasticity, **kwargs):
        rows = records[key]
        rows.append((seed, ms, int(plasticity.km[0]), kwargs))
        plasticity.km[0] = len(rows)  # unique snapshot token, not a weight update

    ctx = SimpleNamespace(network=lambda seed: None, background_hz=0, background_mv=0)
    d = SimpleNamespace(load_reference=lambda: (dict(fit=None, parameters={}), ctx, None),
                        paired_sugar_windows=retention.ix.base.d.paired_sugar_windows,
                        cond=SimpleNamespace(simulate=record))
    monkeypatch.setattr(retention, "ix", SimpleNamespace(base=SimpleNamespace(d=d), setup=lambda *_: None,
                        learned=SimpleNamespace(cond=SimpleNamespace(_S=STATE))))
    monkeypatch.setattr(retention, "restore", restore)
    monkeypatch.setattr(retention, "OUT", tmp_path)
    for seed in range(6):
        retention.resume(seed)
    assert len(records) == 24
    for (seed, order, group), rows in records.items():
        assert len(rows) == 28
        with np.load(tmp_path/f"{seed}-{order}-{group}.npz") as saved:
            stages = []
            last = None
            for index, (trial_seed, ms, token, kwargs) in enumerate(rows):
                header, *parts = next(lines).split(" | ")
                parent, name, actual_seed = header.split()
                assert int(actual_seed) == trial_seed
                assert token == (index if name == last else saved[parent].item())
                if name != last:
                    if last is not None:
                        assert saved[last].item() == index
                    stages.append(name)
                last = name
                slots = []
                if "poisson_inputs" in kwargs:
                    slots = [(kwargs["poisson_inputs"], kwargs["stim_window_ms"]), *kwargs["extra_inputs"]]
                edges = sorted({0, int(ms*10)} | {int(t*10) for _, window in slots for t in window})
                assert len(parts) == len(edges)-1
                for part, lo, hi in zip(parts, edges[:-1], edges[1:], strict=True):
                    length, *values = map(int, part.split())
                    assert length == hi-lo
                    expected = [(k,v) for rates, (a,b) in slots if a*10 <= lo < b*10
                                for k,v in rates.items()]
                    assert list(zip(values[::2], values[1::2], strict=True)) == expected
            assert saved[last].item() == len(rows)
            assert len(stages) == 10 and set(stages) == set(saved.files) - {"graph", "trained", "naive"}
    assert next(lines, None) is None


def test_retention_comparator_without_neural_steps(tmp_path):
    import pytest
    from check_native_retention import STAGES, reference, compare_stages

    path = tmp_path/"stages.npz"
    matrices = {k: np.full((222,48), 1./(i+1), dtype="<f8") for i,k in enumerate(sorted(STAGES))}
    initial = {k: matrices[k] for k in ("naive", "trained")}
    np.savez(path, graph="abc", **matrices)
    expected = reference(path, "abc", initial)
    with pytest.raises(ValueError, match="mismatched graph"):
        reference(path, "def", initial)
    with pytest.raises(ValueError, match="wrong reference"):
        reference(path, "abc", dict(trained=matrices["naive"]))
    raw = b"".join((name+"\n").encode()+matrix.tobytes() for name,matrix in expected.items())
    report = compare_stages(raw, expected)
    assert len(report) == 12 and all(item["exact"] for item in report.values())
    damaged = bytearray(raw)
    damaged[-8] ^= 1
    mismatch = compare_stages(bytes(damaged), expected)
    assert mismatch["trained"]["differences"]["trained"]["index"] == [221,47]
    for bad in (raw[:-1], raw+b"!", raw[1:]):
        with pytest.raises(ValueError):
            compare_stages(bad, expected)
    del matrices["AB_no_sugar"]
    np.savez(path, graph="abc", **matrices)
    with pytest.raises(ValueError, match="incomplete"):
        reference(path, "abc", initial)


def test_debug_matrix_handoff_without_neural_steps(tmp_path):
    import pytest
    local = ROOT/"data/local"
    directory = local/"conditioning98/android-dual/seed0"
    runs = local/"l1em_public_connectome/runs/control/mujoco_v1"
    source = tmp_path/"handoff.cpp"
    source.write_text(r'''
#include "matched_retention.hpp"
#include <cassert>
#include <iostream>
using namespace oraclarva;
int main(int argc, char** argv) {
  assert(argc == 5);
  MobileBrain original(std::string(argv[1])+"/brain.olb"), archived(argv[2]);
  auto input = ReadConditioning(std::string(argv[1])+"/training.cfg", original.counts().size());
  input.reward_a = std::string(argv[3])=="A+";
  archived.Attach(input.config);
  auto km = archived.plasticity().weights();
  auto restore = [&](const auto& matrix) {
    auto fresh = original;
    const auto states = MatchedRetention::FromWeights(fresh, matrix, input, argv[4], false);
    assert(states.size()==2 && states.at("trained")==matrix && fresh.plasticity().weights()==matrix);
    return states.at("naive");
  };
  auto naive = restore(km);
  auto reject = [&](auto bad) {
    try { restore(bad); } catch (const std::exception&) { return; }
    throw std::logic_error("accepted invalid restore");
  };
  auto bad = km;
  for (double value : {-1., naive[0]+1., std::nan("")}) { bad[0]=value; reject(bad); }
  bad=km; bad.pop_back(); reject(bad);
  input.seed=1; reject(km);
  std::cout.write(reinterpret_cast<const char*>(km.data()), km.size()*sizeof(double));
}
''')
    exe = tmp_path/"handoff"
    subprocess.run(["c++", "-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "-D__ANDROID__", "-DORACLARVA_MATCHED_DEBUG", "-DORACLARVA_MUJOCO_PROBE",
                    "-I", ROOT/"native", ROOT/"native/mobile_brain.cpp",
                    ROOT/"native/mobile_plasticity.cpp", source, "-o", exe], check=True)
    for order in ("AB", "BA"):
        for group in ("A+", "B+"):
            slot = order.index(group[0])+1
            graph = runs/f"matched_training98/0-{slot}-{group}.olb"
            archive = runs/f"matched_retention98/0-{order}-{group}.npz"
            if not all(p.is_file() for p in (graph, archive, directory/"brain.olb", directory/"training.cfg")):
                pytest.skip("local matched training and retention archives required")
            raw = subprocess.check_output([exe, directory, graph, group, order])
            with np.load(archive) as states:
                assert raw == states["trained"].tobytes()
