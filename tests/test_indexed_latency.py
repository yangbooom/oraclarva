"""Synthetic timing records only. Never invokes JNI."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from profile_indexed_latency import summarize


def test_indexed_latency_filters_warmup_and_requires_parity():
    expected = dict(indexed_bilateral="frames/sides")
    row = dict(**expected, odor_left_max_abs=0., odor_right_max_abs=1e-12,
               advance=[100_000_000]*2000+[2_000_000]*18000, refresh=[2_000]*20000,
               validate=[500]*20000)
    report = summarize(row, expected)
    assert report["jni_realtime"] == .5 and report["refresh_to_advance"] == .001
    assert report["advance"]["p50_p95_us"] == [2000., 2000.]
    for change in (dict(indexed_bilateral="other"), dict(odor_right_max_abs=1e-8),
                   dict(refresh=row["refresh"][:-1]), dict(advance=[0]*20000),
                   dict(validate=[float("nan")]*20000)):
        with pytest.raises(ValueError):
            summarize(row | change, expected)


def test_indexed_dense_requires_debug_and_keeps_release_off(tmp_path):
    from build_android_host_bridge import ROOT, jdk_home
    import subprocess
    import mujoco

    app = ROOT/"android/app"
    gradle = (app/"build.gradle.kts").read_text()
    assert 'gradleProperty("oraclarvaIndexedDenseDebug")' in gradle
    assert '-DORACLARVA_INDEXED_DENSE_DEBUG=OFF' in gradle.split('release {')[1]
    cpp = app/"src/main/cpp"
    bad = subprocess.run(["cmake", "-S", cpp, "-B", tmp_path/"no-indexed", "-DCMAKE_BUILD_TYPE=Debug",
                          "-DORACLARVA_INDEXED_DENSE_DEBUG=ON"], capture_output=True)
    assert bad.returncode and b"Indexed live specialization requires" in bad.stderr
    jni = jdk_home()/"include"
    args = ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fsyntax-only",
            "-I", jni, "-I", jni/sys.platform, "-I", ROOT/"native", "-I", Path(mujoco.__file__).parent/"include",
            "-D__ANDROID__", "-DORACLARVA_PROBE_COUNTER", "-DORACLARVA_PROBE_THIN",
            "-DORACLARVA_TEST_TWO_SITE", "-DORACLARVA_TEST_IMPLICIT", "-DORACLARVA_TEST_ACTUATION",
            "-DORACLARVA_TEST_DENSE_DERIVATIVE", "-DORACLARVA_INDEXED_DENSE_DEBUG",
            "-DORACLARVA_DEVICE_IMPLICIT_DEBUG", cpp/"indexed_bridge.cpp", ROOT/"native/mobile_mujoco.cpp"]
    subprocess.run(args, check=True)
    subprocess.run([*args[:-2], "-DORACLARVA_SQUARE_BODY", cpp/"square_live_bridge.cpp"],check=True)
    bad = subprocess.run([*args, "-DNDEBUG"], capture_output=True)
    assert bad.returncode and b"Indexed retrieval requires" in bad.stderr


@pytest.mark.parametrize("case", ["A+/B/-1", "B+/A/1", "off/A/-1"])
def test_selected_indexed_case_reaches_java_without_simulation(tmp_path, monkeypatch, case):
    import json
    import profile_indexed_latency as profile

    group, odor, sign = case.split("/")
    expected = dict(group=group, odor=odor, sign=int(sign), indexed_bilateral="frames/sides")
    monkeypatch.setattr(profile, "expected_panel", lambda path: {case: expected})
    monkeypatch.setattr(profile, "jdk_home", lambda: tmp_path)
    monkeypatch.setattr(profile.subprocess, "run", lambda *args, **kwargs: None)

    def fake(command):
        assert command[-3:] == [group, odor, sign]
        return json.dumps(dict(indexed_bilateral="frames/sides", odor_left_max_abs=0,
                              odor_right_max_abs=0, advance=[1]*20000,
                              refresh=[1]*20000, validate=[1]*20000))

    monkeypatch.setattr(profile.subprocess, "check_output", fake)
    assert profile.run(tmp_path, case)["case"] == case
    with pytest.raises(ValueError, match="unknown indexed case"):
        profile.run(tmp_path, "wrong")


def test_pacing_rejects_wrong_frame_and_measures_skips():
    from indexed_pacing import summarize
    import numpy as np
    reference = np.zeros((20000,71))
    reference[:,1] = np.arange(1,20001)
    rows = np.zeros((2001,75),dtype="<i8")
    rows[:,0] = np.arange(len(rows))
    rows[-1,0] += 1
    rows[:,1] = rows[:,0]*1_000_000_000//60
    rows[:,2:4] = 9_000_000
    rows[-2,2:4] = 17_000_000
    rows.view("<f8")[1:,4:] = reference[9::10]
    report = summarize(rows.tobytes(), reference)
    assert report["skipped_slots"] == report["over_10ms"] == report["over_frame"] == 1
    assert report["ticks_p50_p95"] == [10,10]
    assert report["clock_lag_ms_p50_p95_p99_max"][-1] == pytest.approx(13359.)
    assert 0 < report["clock_lag_over_50ms"] < report["frames"]
    rows[12,-1] = 1
    with pytest.raises(AssertionError):
        summarize(rows.tobytes(), reference)
    with pytest.raises(ValueError):
        summarize(rows[:-1].tobytes(), reference)


def test_background_pacing_allows_repeat_and_checks_snapshot():
    from indexed_pacing import summarize
    import numpy as np
    ref = np.zeros((20000,71))
    ref[:,1] = np.arange(1,20001)
    rows = np.zeros((5,75),dtype="<i8")
    rows[:,0] = np.arange(len(rows))
    rows[:,1] = rows[:,0]*16_666_667
    rows[-1,1] = 20_000_000_000
    rows[-1,0] = 1200
    rows[:,2:4] = 10_000
    rows.view("<f8")[:,5] = [0,0,5,5,20000]
    report = summarize(rows.tobytes(), ref, True)
    assert report["repeated_frames"] == 2 and "read_ms_p50_p95_p99_max" in report
    assert report["first_3s"]["samples"] == 3 and report["after_3s"]["samples"] == 1
    rows[-1,1] -= 1_000_000
    with pytest.raises(ValueError, match="early"):
        summarize(rows.tobytes(), ref, True)
    rows[-1,1] += 1_000_000
    rows.view("<f8")[3,5] = 6
    with pytest.raises(ValueError, match="partial"):
        summarize(rows.tobytes(), ref, True)


def test_deadline_replay_only_publishes_finished_work():
    from indexed_pacing import compare_schedule
    import numpy as np
    costs = np.full(20000, 900_000)
    clear = compare_schedule(costs)
    assert clear["later_slots"] == 0 and clear["earlier_slots"] == 1200
    assert clear["new_p50_p95_max_ms"][-1] < 5
    costs[:1000] = 1_200_000
    blocked = compare_schedule(costs)
    assert blocked["later_slots"] == 0
    assert 0 < blocked["over_50ms_after"] <= blocked["over_50ms_before"]
    with pytest.raises(ValueError):
        compare_schedule(costs[:-1])
