from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from check_android_square_live import compare


def test_incremental_pose_event_and_input_guards():
    trace = np.zeros((11000,46))
    frames = np.zeros((11000,71))
    frames[:,1] = np.arange(1,11001)
    frames[:,2] = frames[:,1]*.001
    frames[:,17:19] = .5
    frames[1000:3000,21] = 6
    trace[77,45] = 1
    frames[77:,16] = 1
    frames[77:,70] = 1
    assert compare(frames,trace,"A")["cast_sides"] == [0.,1.]
    for index in ((77,70),(999,21),(2999,21),(5000,30),(10000,10)):
        changed = frames.copy()
        changed[index] += 1
        with pytest.raises((AssertionError,ValueError)):
            compare(changed,trace,"A")


def test_square_launcher_is_opt_in_and_uses_full_body():
    app = ROOT/"android/app"
    name = "{http://schemas.android.com/apk/res/android}"
    debug = ET.parse(app/"src/debug/AndroidManifest.xml")
    square = next(node for node in debug.findall("application/activity") if node.get(name+"name")==".SquareViewActivity")
    assert square.get(name+"enabled") == "${squareLauncher}"
    assert "SquareViewActivity" not in (app/"src/main/AndroidManifest.xml").read_text()
    assert 'manifestPlaceholders["squareLauncher"] = squareDebug.get().toString()' in (app/"build.gradle.kts").read_text()
    view = (app/"src/debug/kotlin/org/oraclarva/mobile/SquareViewActivity.kt").read_text()
    assert 'SquareFrames.open(root,"0-0-0-0",odor)' in view and "intent." not in view
    assert "scene.drawExternalFrame(frame)" in view and "lifecycle.destroy" in view


def test_dense_opt_in_is_only_for_square_display():
    cpp = ROOT/"android/app/src/main/cpp"
    raw = (cpp/"square_live_bridge.cpp").read_text()
    assert "#ifdef ORACLARVA_INDEXED_DENSE_DEBUG\n    core.loop.body().EnableDenseDerivative();" in raw
    assert "if(ticks && !core.loop.body().DenseDerivativeActive())" in raw
    assert "EnableDenseDerivative" not in (cpp/"square_bridge.cpp").read_text()
