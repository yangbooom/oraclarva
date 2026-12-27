"""Compare the Android live loader's six actual bundles before tick zero."""
from pathlib import Path
import re
import subprocess
import struct

import numpy as np
import pytest

from tools.build_android_host_bridge import ROOT, jdk_home


def changed_edges(base, learned, config):
    n, edges, seed = struct.unpack_from("<III", base, 8)
    assert (n, edges, seed) == (3066, 110492, 0)
    offsets = np.frombuffer(base, "<u4", n+1, 36)
    target_offset = 36+4*(n+1)
    targets = np.frombuffer(base, "<u2", edges, target_offset)
    start = target_offset+2*edges
    end = start+8*edges
    assert base[:start] == learned[:start] and base[end:] == learned[end:]
    before, after = (np.frombuffer(raw, "<f8", edges, start) for raw in (base, learned))
    changed = np.flatnonzero(before.view("<u8") != after.view("<u8"))
    sources = np.searchsorted(offsets, changed, side="right")-1
    kc, mbon = [set(map(int, row.split()[1:])) for row in config.splitlines()[1:3]]
    assert set(sources) <= kc and set(targets[changed]) <= mbon
    assert (after[changed] >= 0).all() and (after[changed] < before[changed]).all()
    return len(changed)


def test_indexed_live_common_rng_and_gradient():
    cpp = ROOT/"android/app/src/main/cpp"
    cmake = (cpp/"CMakeLists.txt").read_text()
    definitions = re.findall(r"target_compile_definitions\(oraclarva_indexed PRIVATE ([^)]*)\)", cmake)
    assert {"ORACLARVA_PROBE_COUNTER=1", "ORACLARVA_PROBE_THIN=1"} in [set(d.split()) for d in definitions]
    bridge = (cpp/"indexed_bridge.cpp").read_text().split("IndexedProbe_liveOpen(", 1)[1]
    assert "core->gradient=sign*5000." in bridge and "core.loop.Step(.5,0.,core.gradient)" in bridge
    assert "ConditionBeforeProbe" not in bridge


def test_indexed_live_inputs_and_initial_state(tmp_path):
    local = ROOT/"data/local"
    source = (local/"conditioning98/android-dual/seed0").resolve()
    assets = local/"indexed-playback-assets/indexed98"
    if not all(p.is_file() for p in (source/"brain.olb", assets/"A.olb", assets/"B.olb")):
        pytest.skip("requires local indexed Debug graphs")
    jdk = jdk_home()/"bin"
    package = Path("org/oraclarva/mobile")
    helper = ROOT/"tools/android_host_bridge"/package
    subprocess.run([jdk/"javac", "--release", "17", "-d", tmp_path,
                    ROOT/"android/app/src/debug/java"/package/"IndexedProbe.java",
                    helper/"IndexedInputs.java", helper/"IndexedPairedInputs.java"], check=True)
    for name, args in [("IndexedInputs", [source]), ("IndexedPairedInputs", [source, assets])]:
        subprocess.run([jdk/"java", "-cp", tmp_path, "org.oraclarva.mobile."+name, *args, tmp_path],
                       check=True, capture_output=True)
    probe = tmp_path/"initial.cpp"
    probe.write_text(r'''
#include "mobile_brain.hpp"
#include <cassert>
using namespace oraclarva;
MobileOdorLoop load(std::string dir) { return MobileOdorLoop(dir+"/brain.olb",dir+"/brain.orn"); }
int main(int argc,char** argv) {
  assert(argc==4);
  auto control=load(argv[1]);
  const auto& a=control.brain();
  assert(a.counts().size()==3066 && a.ring().size()==3066*18);
  for (int i=2;i<argc;++i) {
    auto paired=load(argv[i]);
    const auto& b=paired.brain();
    assert(a.counts()==b.counts() && a.voltage()==b.voltage() && a.conductance()==b.conductance());
    assert(a.ring()==b.ring() && a.refractory()==b.refractory());
    assert(a.background_next()==b.background_next());
    assert(control.sensory()==paired.sensory() && paired.emitted_mdn()==0 && control.emitted_mdn()==0);
  }
}
''')
    exe = tmp_path/"initial"
    subprocess.run(["c++", "-std=c++17", "-ffp-contract=off", "-D__ANDROID__",
                    "-DORACLARVA_PROBE_COUNTER=1", "-DORACLARVA_PROBE_THIN=1", "-I", ROOT/"native",
                    ROOT/"native/mobile_brain.cpp", ROOT/"native/mobile_plasticity.cpp",
                    probe, "-o", exe], check=True)
    for odor in ("A", "B"):
        off = tmp_path/odor
        original = (off/"brain.olb").read_bytes()
        for group, expected in (("A+", 96), ("B+", 203)):
            trained = tmp_path/(group+odor)
            assert {p.name for p in trained.iterdir()} == {p.name for p in off.iterdir()}
            for path in off.iterdir():
                if path.name != "brain.olb":
                    assert path.read_bytes() == (trained/path.name).read_bytes()
            graph = (trained/"brain.olb").read_bytes()
            assert changed_edges(original, graph, (source/"training.cfg").read_text()) == expected
        subprocess.run([exe, off, tmp_path/("A+"+odor), tmp_path/("B+"+odor)], check=True)
