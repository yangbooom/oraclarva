"""Inspect the fixed head-touch protocol. No body or neural simulation."""
import sys
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOBILE = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"


def test_schedule_boundaries_and_wrong_protocol(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 required")
    mujoco = pytest.importorskip("mujoco")
    source = tmp_path/"schedule.cpp"
    source.write_text(r'''
#include "mobile_touch.hpp"
#include <sstream>
#include <iostream>
int main() {
  try {
    oraclarva::MobileTouch touch(std::cin);
    for (int step : {11999,12000,12001,12002,12499,12500,39999}) {
      const auto& input = touch.At(step);
      std::cout << input.brain.size() << " " << input.cord.size() << "\n";
      if (!input.brain.empty() && input.brain[0].rate_hz!=150.) return 4;
      if (!input.cord.empty() && input.cord.at(1)!=4e-9) return 4;
    }
  } catch (const std::exception&) { return 2; }
}
''')
    exe = tmp_path/"schedule"
    subprocess.run([compiler,"-std=c++17","-Wall","-Wextra","-Werror","-I",ROOT/"native",
                    "-I",Path(mujoco.__file__).parent/"include",source,"-o",exe],check=True)
    line = "12000 12500 150.0 12002 4e-09 1 "+" ".join(map(str,range(34)))
    def run(text):
        return subprocess.run([exe],input=text,text=True,capture_output=True)
    assert run(line).stdout.splitlines()==["0 0","34 1","34 1","34 0","34 0","0 0","0 0"]
    for bad in (line.replace("12002","12003"),line.replace("150.0","160.0"),
                line+" 35",line.replace("32 33","32 32"),line.replace("32 33","32 3066")):
        assert run(bad).returncode==2


def test_touch_ui_and_hash():
    sys.path.insert(0,str(ROOT/"tools"))
    from export_android_touch import MANIFEST_SHA256, TOUCH_SHA256
    source = (MOBILE/"ResearchOrganism.kt").read_text()
    assert MANIFEST_SHA256 in source and TOUCH_SHA256 in source
    bridge = (ROOT/"android/app/src/main/cpp/research_bridge.cpp").read_text()
    assert "nativeResearchCreateTouch" in source and "touch.cfg" in source
    assert "head touch" in (MOBILE/"MainActivity.kt").read_text().lower()
    assert "40000" in (MOBILE/"OraclarvaRenderer.kt").read_text()
    assert "core.touch->At" in bridge and "last_mdn" in bridge
    assert "touch.At(i)" in (ROOT/"native/research_touch.cpp").read_text()


def test_jni_report_rejects_shifted_touch_and_delivery():
    sys.path.insert(0,str(ROOT/"tools"))
    import numpy as np
    from check_android_touch_jni import summarize
    state = np.zeros((40000,69))
    state[:,1] = np.arange(1,40001)
    state[:,2] = state[:,1]*.001
    state[:,30:69:3] = -np.arange(13)*100.
    state[12000:12500,20:22] = (34,150.)
    state[12000:12002,22] = 4e-9
    state[12000:,23] = 1
    state[12001:,19] = 1
    reference = dict(pre_touch_forward_um_5s=0.,displacement_0_5s_um=0.,displacement_5_15s_um=0.,
                     brain_mdn_spikes=1,axial_mdn_spikes=0,backup=False,forward_resumes=False,axial_counts={})
    assert summarize(state,reference)["matches_saved_precision"]
    state[12000,19] = 1
    with pytest.raises(ValueError,match="delivery"):
        summarize(state,reference)
    state[12000,19] = 0
    state[12002,22] = 4e-9
    with pytest.raises(ValueError,match="timing"):
        summarize(state,reference)
