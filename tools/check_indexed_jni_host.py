"""Build and preflight the isolated JVM indexed diagnostic. Only --run starts simulations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


from check_android_cmake_host import check
from check_android_indexed import references, DATA, paired_references
from build_android_host_bridge import ROOT, jdk_home

PACKAGE = Path("org/oraclarva/mobile")


def verify_output(text, expected):
    rows = text.splitlines()
    if len(rows) != 4 or set(expected) != {"A/-1","A/1","B/-1","B/1"}:
        raise ValueError("Need four indexed controls")
    for row, key in zip(rows, ("A/-1","A/1","B/-1","B/1"), strict=True):
        if row != f"{key} {expected[key]}":
            raise ValueError(f"Wrong channel or 20,000 × 46 trace for {key}: {row}")
    return True


def verify_paired(text, expected):
    if text.splitlines() != [f"{key} {value}" for key,value in expected.items()]:
        raise ValueError("Paired group, odor, direction, graph, channels or trace mismatch")
    return True


def preflight(directory, run, reuse=False, paired=False):
    jdk = jdk_home()/"bin"
    expected = references()
    build = directory/"specialized"
    if reuse:
        metadata = {"reused": str(build)}
    else:
        metadata = check(directory, True, True, indexed=True)
        subprocess.run([jdk/"javac", "--release", "17", "-d", build,
                    ROOT/"android/app/src/debug/java"/PACKAGE/"IndexedProbe.java",
                    ROOT/"tools/android_host_bridge"/PACKAGE/"IndexedHost.java"], check=True)
    command = [jdk/"java", "-XX:ActiveProcessorCount=1", "-Xcheck:jni",
               f"-Djava.library.path={build}", "-cp", build, "org.oraclarva.mobile.IndexedHost"]
    if subprocess.check_output(command,text=True).strip() != "linked-no-trial":
        raise ValueError("Failed to link indexed JNI")
    extension = "dylib" if sys.platform == "darwin" else "so"
    library = build/f"liboraclarva_indexed.{extension}"
    report = dict(build=metadata, jvm_linked=True, indexed_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                  reference=expected, simulated_ms=0, parity=None)
    inputs = (ROOT/"data/local/conditioning98/android-dual/seed0").resolve()
    if paired:
        prepared, paired_expected = paired_references(expected)
        with tempfile.TemporaryDirectory() as work:
            import os
            subprocess.run([jdk/"javac", "--release", "17", "-cp", build, "-d", work,
                            ROOT/"tools/android_host_bridge"/PACKAGE/"IndexedLearnedHost.java"], check=True)
            runner = [*command[:-2], os.pathsep.join((work, str(build))), "org.oraclarva.mobile.IndexedLearnedHost"]
            def invoke(mode):
                return subprocess.check_output([*runner,mode,inputs,work,DATA/"cross_square98"],text=True)
            verify_paired(invoke("--prepare"), prepared)
            report.update(paired_inputs=prepared, reference=paired_expected)
            if run:
                output = invoke("--run")
                report.update(parity=verify_paired(output,paired_expected),simulated_ms=160000,observed=output.splitlines())
    elif run:
        output = subprocess.check_output([*command,"--run",inputs,directory],text=True)
        report.update(parity=verify_output(output,expected), simulated_ms=80000, observed=output.splitlines())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="Run A/B × ±Y sequentially, 20 s each")
    parser.add_argument("--paired",action="store_true",help="Check baked A+/B+ graphs instead of learning-off controls")
    builds = parser.add_mutually_exclusive_group()
    builds.add_argument("--build-dir",type=Path,help="Retain artifacts under a new directory")
    builds.add_argument("--reuse",type=Path,help="Use a local trusted build from --build-dir")
    args = parser.parse_args()
    if args.reuse:
        result = preflight(args.reuse.resolve(strict=True),args.run,reuse=True,paired=args.paired)
    elif args.build_dir:
        directory = args.build_dir.resolve()
        directory.mkdir()
        result = preflight(directory,args.run,paired=args.paired)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = preflight(Path(tmp),args.run,paired=args.paired)
    print(json.dumps(result,indent=2))
