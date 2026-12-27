"""Test Debug digest collection without opening a JNI handle."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from build_android_host_bridge import ROOT, jdk_home
from check_android_bilateral import PANEL, device_command, expected_panel, verify


def test_java_live_digest_without_jni(tmp_path):
    jdk = jdk_home()/"bin"
    helper = tmp_path/"Display.java"
    helper.write_text(r'''
package org.oraclarva.mobile;
final class Display {
    public static void main(String[] args) throws Exception {
        for (String spec : args) {
            var digest = new IndexedProbe.LiveDigest();
            try { digest.finish(); throw new AssertionError("empty"); }
            catch (IllegalStateException expected) {}
            double[] state = new double[71];
            state[1]=1; state[2]=.001; state[69]=1;
            try { digest.append(state); throw new AssertionError("bad union"); }
            catch (IllegalStateException expected) {}
            state[69]=0;
            int[] mask = new int[20000];
            if (!spec.isEmpty()) for (String token : spec.split(",")) {
                int code = Integer.parseInt(token);
                mask[code/2] |= 1 << (code%2);
            }
            for (int t=0; t<20000; t++) {
                state[1]=t+1; state[2]=(t+1)*.001;
                state[16]+=mask[t]==0?0:1;
                state[69]+=mask[t]&1; state[70]+=mask[t]>>1;
                state[68]=-t*.125;
                digest.append(state);
            }
            System.out.println(digest.finish());
        }
    }
}
''')
    subprocess.run([jdk/"javac", "--release", "17", "-d", tmp_path, helper,
                    ROOT/"android/app/src/debug/java/org/oraclarva/mobile/IndexedProbe.java"], check=True)
    cases = {"synthetic": [[0, 0], [0, 1], [19999, 1]], "silent": []}
    if PANEL.exists():
        cases.update({k: v["events"] for k, v in json.loads(PANEL.read_text()).items()})
    args = [",".join(str(2*t+s) for t,s in events) for events in cases.values()]
    digests = subprocess.check_output([jdk/"java", "-cp", tmp_path, "org.oraclarva.mobile.Display",
                                        *args], text=True).splitlines()
    for events, digest in zip(cases.values(), digests, strict=True):
        sides = np.zeros((20000, 2), dtype=np.uint8)
        for tick, side in events:
            sides[tick, side] = 1
        x = np.zeros((20000, 69), dtype="<f8")
        x[:, 1] = np.arange(1, 20001)
        x[:, 2] = x[:, 1]*.001
        x[:, 16] = sides.max(1).cumsum()
        x[:, 68] = -np.arange(20000)*.125
        assert digest == hashlib.sha256(x.tobytes()).hexdigest()+"/"+hashlib.sha256(sides.tobytes()).hexdigest()


def test_host_panel_and_device_output(tmp_path):
    if not PANEL.exists():
        pytest.skip("requires verified host JNI panel")
    panel = expected_panel(PANEL)
    assert len(panel) == 12
    def capture(row):
        return "INSTRUMENTATION_RESULT: research="+json.dumps(row)+"\nINSTRUMENTATION_CODE: -1\n"
    for expected in panel.values():
        command = device_command("TEST", expected)
        assert command[command.index("bilateral")+1] == "1"
        assert command[command.index("group")+1] == expected["group"]
        report = expected | dict(odor_left_max_abs=0, odor_right_max_abs=1e-12)
        assert verify(capture(report), expected) == report
        with pytest.raises(ValueError, match="odor"):
            verify(capture(expected), expected)
        frame, sides = expected["indexed_bilateral"].split("/")
        for change in (dict(odor_left_max_abs=False), dict(odor_right_max_abs=1.01e-12),
                       dict(odor_left_max_abs=-1e-15), dict(seed=False), dict(sign=-expected["sign"]), dict(ticks=19999),
                       dict(indexed_bilateral=frame+"/"+"0"*64), dict(indexed_bilateral="0"*64+"/"+sides)):
            with pytest.raises(ValueError):
                verify(capture(report | change), expected)
    bad = tmp_path/"bad.json"
    bad.write_bytes(PANEL.read_bytes()+b" ")
    with pytest.raises(ValueError):
        expected_panel(bad)


def test_device_odor_check_with_saved_jni_frames(tmp_path):
    folder = ROOT/"data/local/conditioning98/odor-check.pgShD5"
    if not PANEL.exists() or not all((folder/f"{s}.npz").is_file() for s in ("positive", "negative")):
        pytest.skip("requires archived JNI captures")
    helper = tmp_path/"Stored.java"
    helper.write_text(r'''
package org.oraclarva.mobile;
import java.nio.*;
final class Stored {
    public static void main(String[] args) throws Exception {
        var data = ByteBuffer.wrap(System.in.readAllBytes()).order(ByteOrder.LITTLE_ENDIAN);
        var digest = new IndexedProbe.LiveDigest();
        var odor = new IndexedProbe.OdorCheck(Integer.parseInt(args[0]));
        double[] state = new double[71];
        while (data.hasRemaining()) {
            for (int i=0;i<71;i++) state[i]=data.getDouble();
            digest.append(state);
            odor.append(state);
        }
        var value = new IndexedProbe.LiveResult(digest.finish(), odor);
        System.out.println(value.digest+" "+value.leftMax+" "+value.rightMax);
    }
}
''')
    jdk = jdk_home()/"bin"
    subprocess.run([jdk/"javac", "--release", "17", "-d", tmp_path, helper,
                    ROOT/"android/app/src/debug/java/org/oraclarva/mobile/IndexedProbe.java"], check=True)
    panel = expected_panel(PANEL)
    for name, sign in (("positive", 1), ("negative", -1)):
        with np.load(folder/f"{name}.npz") as data:
            frames = data["frames"]
            expected = panel[str(data["case"])]
        command = [jdk/"java", "-cp", tmp_path, "org.oraclarva.mobile.Stored", str(sign)]
        raw = subprocess.check_output(command, input=frames.tobytes())
        digest, left, right = raw.decode().split()
        report = expected | dict(indexed_bilateral=digest, odor_left_max_abs=float(left),
                                 odor_right_max_abs=float(right))
        verify("INSTRUMENTATION_RESULT: research="+json.dumps(report)+"\nINSTRUMENTATION_CODE: -1", expected)
        print(name, left, right)
        frames[0, [17,18]] = frames[0, [18,17]]
        bad = subprocess.run(command, input=frames.tobytes(), capture_output=True)
        assert bad.returncode != 0 and b"indexed display odor mismatch" in bad.stderr
