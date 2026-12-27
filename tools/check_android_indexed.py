"""Verify fixed seed-0 indexed controls without simulation. --device runs one installed probe."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from android_instrumentation import research_result
from build_android_host_bridge import ROOT, jdk_home
from export_android_conditioning import verify_training, digest


def references():
    source = ROOT/"data/local/conditioning98/android-dual/seed0"
    folder = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/indexed_memory98/intact/learning_off"
    spec = verify_training(source)
    if digest(source/"manifest.json") != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b":
        raise ValueError("Expected original seed-0 input")
    reference = json.loads((folder/"0.json").read_text())
    if (reference["arm"], reference["condition"], reference["seed"]) != ("intact", "learning_off", 0):
        raise ValueError("Expected indexed off reference")
    package = Path("org/oraclarva/mobile")
    jdk = jdk_home()/"bin"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([jdk/"javac", "--release", "17", "-d", tmp, "-h", tmp,
                        ROOT/"android/app/src/debug/java"/package/"IndexedProbe.java",
                        ROOT/"tools/android_host_bridge"/package/"IndexedInputs.java"], check=True)
        hashes = subprocess.check_output([jdk/"java", "-cp", tmp,
                  "org.oraclarva.mobile.IndexedInputs", source.resolve(), tmp], text=True).splitlines()
        import mujoco
        jni = jdk.parent/"include"
        import sys
        subprocess.run(["c++","-std=c++17","-fsyntax-only","-Wall","-Wextra","-Werror","-D__ANDROID__",
                        "-DORACLARVA_PROBE_COUNTER","-DORACLARVA_PROBE_THIN","-I",jni,
                        "-I",jni/("darwin" if sys.platform=="darwin" else "linux"),"-I",ROOT/"native",
                        "-I",Path(mujoco.__file__).parent/"include","-include",next(Path(tmp).glob("*.h")),
                        ROOT/"android/app/src/main/cpp/indexed_bridge.cpp"],check=True)
        results = {}
        for odor, channel in zip(("A","B"),hashes,strict=True):
            prepared = Path(tmp)/odor
            for name in spec["files"]:
                if name not in ("brain.orn","brain_b.orn","training.cfg") and digest(prepared/name)!=spec["files"][name]:
                    raise ValueError("Body or graph changed")
            for sign in (-1,1):
                trials = [t for t in reference["trials"] if (t["odor"],t["sign"]) == (odor,sign)]
                if len(trials)!=2 or {t["group"] for t in trials}!={"A+","B+"}:
                    raise ValueError("Missing control")
                values = []
                for t in trials:
                    if t["graph"]!=digest(prepared/"brain.olb") or t["channels"]!=channel:
                        raise ValueError("Different graph or channels")
                    with np.load(folder/"seed0"/f'{t["group"]}{odor}_{sign}.npz') as data:
                        trace = data["trace"]
                    if trace.shape != (20000,46) or trace.dtype != np.dtype("<f8") or not np.isfinite(trace).all():
                        raise ValueError("Invalid indexed trajectory")
                    values.append(hashlib.sha256(trace.tobytes()).hexdigest())
                if values[0]!=values[1]:
                    raise ValueError("Untrained A+ and B+ do not agree")
                results[f"{odor}/{sign}"] = channel+"/"+values[0]
        return results


DATA = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1"


def paired_references(controls):
    folder = DATA/"indexed_memory98/intact/paired"
    metadata = json.loads((folder/"0.json").read_text())
    if (metadata["arm"], metadata["condition"], metadata["seed"]) != ("intact", "paired", 0):
        raise ValueError("Wrong indexed trial")
    prepared, expected = {}, {}
    for group in ("A+", "B+"):
        graph = hashlib.sha256((DATA/"cross_square98"/f"0-1-{group}.olb").read_bytes()).hexdigest()
        for odor in ("A","B"):
            for sign in (-1,1):
                trial, = [t for t in metadata["trials"] if (t["group"],t["odor"],t["sign"]) == (group,odor,sign)]
                channel = controls[f"{odor}/{sign}"].split("/")[0]
                if (trial["graph"],trial["channels"]) != (graph,channel):
                    raise ValueError("Wrong paired inputs")
                prefix = f"{group}/{odor}"
                prepared[prefix] = f"{graph}/{channel}"
                with np.load(folder/"seed0"/f"{group}{odor}_{sign}.npz") as archive:
                    a = archive["trace"]
                if a.shape!=(20000,46) or a.dtype!=np.dtype("<f8") or not np.isfinite(a).all():
                    raise ValueError("Bad indexed trajectory")
                expected[f"{prefix}/{sign}"] = prepared[prefix]+"/"+hashlib.sha256(a.tobytes()).hexdigest()
    return prepared, expected


def validate_device(text, expected, odor, sign, group):
    result = research_result(text)
    row = dict(odor=odor, sign=sign)
    if group is None:
        row["indexed_off"] = expected
    else:
        row.update(group=group, indexed_paired=expected)
    if type(result.get("sign")) is not int or result != row:
        raise ValueError("Device indexed trace or condition mismatch")


def stage_paired(prepared):
    destination = ROOT/"data/local/indexed-playback-assets/indexed98"
    destination.mkdir(parents=True,exist_ok=True)
    for group in ("A+","B+"):
        source = DATA/"cross_square98"/f"0-1-{group}.olb"
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != prepared[f"{group}/A"].split("/")[0]:
            raise ValueError("Wrong graph for Android asset")
        (destination/f"{group[0]}.olb").write_bytes(content)
    package = Path("org/oraclarva/mobile")
    jdk = jdk_home()/"bin"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([jdk/"javac", "--release", "17", "-d", tmp,
                        ROOT/"android/app/src/debug/java"/package/"IndexedProbe.java",
                        ROOT/"tools/android_host_bridge"/package/"IndexedPairedInputs.java"], check=True)
        rows = subprocess.check_output([jdk/"java", "-cp", tmp, "org.oraclarva.mobile.IndexedPairedInputs",
                                        (ROOT/"data/local/conditioning98/android-dual/seed0").resolve(),
                                        destination, tmp], text=True).splitlines()
        if rows != [f"{key} {value}" for key,value in prepared.items()]:
            raise ValueError("Android paired graph preparation mismatch")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", metavar="SERIAL")
    parser.add_argument("--odor", choices=["A","B"], default="A")
    parser.add_argument("--sign", type=int, choices=[-1,1], default=-1)
    parser.add_argument("--paired", choices=["A+","B+"], help="Read a frozen trained graph")
    parser.add_argument("--stage-paired", action="store_true", help="Prepare local opt-in Debug assets")
    args = parser.parse_args()
    expected = references()
    if args.paired or args.stage_paired:
        prepared, learned = paired_references(expected)
        if args.stage_paired:
            stage_paired(prepared)
        if args.paired:
            expected = {key.removeprefix(args.paired+"/"):value for key,value in learned.items()
                        if key.startswith(args.paired+"/")}
    if args.device:
        text = subprocess.check_output(["adb","-s",args.device,"shell","am","instrument","-w","-r",
                                       "-e","indexed","1","-e","odor",args.odor,"-e","sign",str(args.sign),
                                       "-e","group",args.paired or "off",
                                       "org.oraclarva.mobile/.ResearchBenchmark"],text=True)
        validate_device(text,expected[f"{args.odor}/{args.sign}"],args.odor,args.sign,args.paired)
    print(json.dumps(dict(device=args.device, group=args.paired or "off", prepared=expected),indent=2))
