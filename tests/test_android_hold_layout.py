"""Trace intact hold transfers from sealed bundles through Android staging into native LIF."""
from hashlib import sha256
import subprocess
import sys

import pytest

from tools.build_android_host_bridge import ROOT, jdk_home

sys.path.insert(0, str(ROOT/"tools"))
from android_research_archive import bundle
from export_research_bundle import verify

HOLD_SHA256 = "627da002325835028af1bae632a34631383805f046a33ca355b3b44bdf4f5296"


def test_hold_transfers_survive_indexed_staging_and_native_load(tmp_path):
    base = ROOT/"data/local"
    dual = base/"conditioning98/android-dual/seed0"
    folders = [base/f"research98/seed{i}" for i in range(6)]
    if not all((p/"cast.hold").is_file() for p in [*folders, dual]):
        pytest.skip("requires the six sealed Step 98 bundles and Android dual inputs")
    for folder in folders:
        assert verify(folder)["files"]["cast.hold"] == HOLD_SHA256
    for folder, training in [(folders[0], False), (dual, True)]:
        payload = bundle(folder, training)
        hold, = (v for k, v in payload.items() if k.endswith("/cast.hold"))
        assert sha256(hold).hexdigest() == HOLD_SHA256

    # Stage with the actual Java Debug method. Do not open a trial or load JNI.
    java = tmp_path/"Stage.java"
    java.write_text("""
package org.oraclarva.mobile;
import java.io.File;
class Stage {
    public static void main(String[] args) throws Exception {
        IndexedProbe.prepare(new File(args[0]),new File(args[1]),Boolean.parseBoolean(args[2]));
    }
}
""")
    jdk = jdk_home()/"bin"
    subprocess.run([jdk/"javac", "-d", tmp_path, java,
                    ROOT/"android/app/src/debug/java/org/oraclarva/mobile/IndexedProbe.java"], check=True)
    cpp = tmp_path/"layout.cpp"
    cpp.write_text(r"""
#include "mobile_cast.hpp"
#include <iomanip>
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  oraclarva::MobileCast cast(argv[1]);
  const auto& rows = cast.hold().outgoing_for_test();
  if (rows.size()!=45) return 3;
  for (const auto& row : rows)
    for (const auto& edge : row)
      if (edge.pre>=29 || edge.delay_steps==100)
        std::cout << edge.pre << ' ' << edge.post << ' ' << std::setprecision(17)
                  << edge.current_a << ' ' << edge.inhibitory << ' ' << edge.delay_steps << '\n';
}
""")
    exe = tmp_path/"layout"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                    "-DORACLARVA_TEST_THORACIC_LAYOUT", "-Inative", "native/lif_core.cpp",
                    "native/mobile_cast.cpp", cpp, "-o", exe], cwd=ROOT, check=True)
    expected = [(29+i, 13+i, 2e-8, 0, 100) for i in range(16)]
    for odor in ("false", "true"):
        stage = tmp_path/odor
        stage.mkdir()
        subprocess.run([jdk/"java", "-cp", tmp_path, "org.oraclarva.mobile.Stage", dual, stage, odor],
                       check=True)
        assert sha256((stage/"cast.hold").read_bytes()).hexdigest() == HOLD_SHA256
        lines = subprocess.check_output([exe, stage/"cast"], text=True).splitlines()
        actual = [(int(a), int(b), float(c), int(d), int(e))
                  for a, b, c, d, e in (line.split() for line in lines)]
        assert actual == expected
