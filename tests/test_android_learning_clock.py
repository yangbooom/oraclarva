"""Run the same timer as Android debug, with no animal, Android SDK or native code."""
import json
import subprocess
from pathlib import Path

from tools.benchmark_android_research import summarize_learning
from tools.build_android_host_bridge import jdk_home


def test_device_clock_on_jvm(tmp_path):
    root = Path(__file__).resolve().parents[1]
    package = Path("org/oraclarva/mobile")
    javac = jdk_home()/"bin/javac"
    subprocess.run([javac, "-d", tmp_path, root/"android/app/src/debug/java"/package/"LearningClock.java",
                    root/"tools/android_host_bridge"/package/"LearningClockProbe.java"], check=True)
    raw = subprocess.check_output([jdk_home()/"bin/java", "-cp", tmp_path,
                                   "org.oraclarva.mobile.LearningClockProbe"])
    timing = json.loads(raw)
    assert timing["training_ns"] == 1800*101
    assert timing["probe_ns"] == 2000*201+1
    assert timing["latency_ns"] == [100]*1800+[200]*2000
    assert summarize_learning(timing, True)["batch_ms_p95"] == 200/1e6


def test_snapshot_fingerprint_covers_unreported_pose_and_frozen_weights(tmp_path):
    import hashlib
    import struct

    root = Path(__file__).resolve().parents[1]
    parity = root/"android/app/src/debug/java/org/oraclarva/mobile/ResearchLearningParity.java"
    probe = tmp_path/"Digest.java"
    probe.write_text("""
import org.oraclarva.mobile.ResearchLearningParity;
class Digest {
    public static void main(String[] args) throws Exception {
        byte[] bytes = System.in.readAllBytes();
        try {
            System.out.println(ResearchLearningParity.summarize(bytes));
            System.out.println(ResearchLearningParity.snapshotDigest(bytes));
        } catch (IllegalStateException e) {
            System.out.println(e.getMessage());
        }
    }
}
""")
    subprocess.run([jdk_home()/"bin/javac", "-d", tmp_path, parity, probe], check=True)
    def invoke(data):
        return subprocess.check_output([jdk_home()/"bin/java", "-cp", tmp_path, "Digest"],
                                       input=data).decode().splitlines()

    k = 222*48*8
    raw = bytearray(3*k + 3066*8 + 2*39*8 + 16)
    for start, value in [(0, 1.), (k, .5), (2*k, .5)]:
        struct.pack_into("<d", raw, start, value)
    struct.pack_into("<qq", raw, len(raw)-16, 42, 380000)
    summary, digest = invoke(raw)
    assert json.loads(summary)["changed"] == 1
    assert digest == hashlib.sha256(raw).hexdigest()
    # X at probe end was not covered by the Y displacement or training pose hash.
    struct.pack_into("<d", raw, len(raw)-16-39*8, .001)
    summary2, digest2 = invoke(raw)
    assert summary2 == summary
    assert digest2 == hashlib.sha256(raw).hexdigest() != digest
    assert invoke(raw[:-1]) == ["wrong snapshot size"]
    raw[2*k] ^= 1
    assert invoke(raw) == ["invalid learned weight"]
