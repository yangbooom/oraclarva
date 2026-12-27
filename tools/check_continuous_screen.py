"""Compare actual Android observation text to saved Python endpoints in a host JVM."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_android_cmake_host import check, jdk_home, ROOT
from export_android_conditioning import verify_training, digest


def run():
    training = ROOT/"data/local/conditioning98/android-dual/seed0"
    verify_training(training)
    tag = digest(training/"manifest.json")
    if tag != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b":
        raise ValueError("Wrong training bundle")
    cache = Path(os.getenv("GRADLE_USER_HOME") or ROOT/"data/local/gradle-cache")
    lib = next((cache/"wrapper/dists/gradle-9.5.0-bin").glob("*/gradle-9.5.0/lib"))
    package = Path("org/oraclarva/mobile")
    host = ROOT/"tools/android_host_bridge"/package
    app = ROOT/"android/app/src"
    jdk = jdk_home()/"bin"
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        check(tmp, True, True, actuation=True)
        build = tmp/"specialized"
        subprocess.run([jdk/"javac", "-d", build, host/"NativeBridge.java",
                        app/"debug/java"/package/"ResearchLearningParity.java"], check=True)
        cp = os.pathsep.join(map(str,[build,lib/"kotlin-stdlib-2.3.20.jar"]))
        subprocess.run([jdk/"java","-XX:ActiveProcessorCount=1","-cp", lib/"*",
                        "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler","-no-stdlib","-no-reflect",
                        "-jvm-target","17","-classpath",cp,"-d",tmp/"kt",host/"ContinuousScreenProbe.kt",
                        app/"main/kotlin"/package/"ContinuousObservation.kt"],check=True)
        raw = subprocess.check_output([jdk/"java", f"-Djava.library.path={build}", "-cp",
                                      cp+os.pathsep+str(tmp/"kt"), "org.oraclarva.mobile.ContinuousScreenProbeKt",
                                      training, tag],text=True)
    return raw


def compare(raw):
    base = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/continuous98/0"
    results = []
    pair = {1: "…", -1: "…"}
    lines = raw.splitlines()
    if len(lines) != 10:
        raise ValueError("Expected two complete trials")
    for sign in (1, -1):
        ref = json.loads((base/f"1_A+_{sign}.json").read_text())
        views = {}
        for tick in (1000, 4000, 18000, 38000):
            direction, time, encoded = lines.pop(0).split()
            if (int(direction), int(time)) != (sign, tick):
                raise ValueError("Unexpected observation clock or direction")
            views[tick] = base64.b64decode(encoded, validate=True).decode()
        if json.loads(lines.pop(0)) != ref:
            raise ValueError(f"Raw JNI snapshot differs from Python for {sign}")
        if ("Training 1/3 · odor A + sugar" not in views[1000] or
                "Training 1/3 · odor B · uniform field" not in views[4000]):
            raise ValueError("Wrong training stimulus label")
        changed = ref["changed"]
        if (f"Frozen probe · {changed} weights changed" not in views[18000] or
                "PDM 0\n" not in views[18000]):
            raise ValueError("Wrong learning boundary")
        delta, pdm = f"{ref['delta_um']:+.2f}", ref["pdm"]
        pair[sign] = f"{delta} / {pdm}"
        required = [f"Complete · {changed} weights changed", f"ΔY {delta} µm · PDM {pdm}",
                    f"ΔY µm / PDM    +Y {pair[1]}    −Y {pair[-1]}"]
        if not all(line in views[38000].splitlines() for line in required):
            raise ValueError(f"Wrong final observation for {sign}: {views[38000]}")
        results.append(dict(sign=sign, snapshot_exact=True, views=views))
    return results


if __name__ == "__main__":
    print(json.dumps(compare(run()), ensure_ascii=False, indent=2))
