"""One SquareProbe.measure host JVM trial and offline reference comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from build_android_host_bridge import ROOT, jdk_home
from check_android_square_capture import ARCHIVE, ODORS, expected, validate

PKG = Path("org/oraclarva/mobile")
DEBUG = ROOT/"android/app/src/debug/java"/PKG


def compile_driver(classes, build, src=DEBUG):
    jdk = jdk_home()/"bin"
    subprocess.run([jdk/"javac","--release","17","-d",classes,src/"SquareBundle.java",
                    src/"SquareProbe.java",ROOT/"tools/android_square_host"/PKG/"SquareHost.java"],check=True)
    return [jdk/"java","-XX:ActiveProcessorCount=1",f"-Djava.library.path={build.resolve()}",
            "-cp",classes,"org.oraclarva.mobile.SquareHost"]


def run(build, key, odor, output, compile_only=False):
    suffix = "dylib" if sys.platform=="darwin" else "so"
    library = (build/f"liboraclarva_indexed.{suffix}").resolve(strict=True)
    reference = expected(key,odor)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = compile_driver(Path(tmp),build)
        if compile_only:
            return dict(compiled=True,executed=False,library=str(library),expected=reference)
        with output.open("x") as capture:
            start = time.monotonic()
            subprocess.run([*cmd,ARCHIVE.parent,key,odor],stdout=capture,check=True)
            wall = time.monotonic()-start
    measured = validate(output.read_text(),reference)
    return dict(platform="host JVM",verified_capture=True,measured=measured,
                output=str(output),library=str(library),jvm_wall_seconds=wall)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build",type=Path)
    parser.add_argument("key")
    parser.add_argument("odor",choices=ODORS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path,help="New capture file. Also retained on a mismatch.")
    mode.add_argument("--compile-only",action="store_true",help="Compile and inspect reference without starting JNI")
    args = parser.parse_args()
    print(json.dumps(run(args.build,args.key,args.odor,args.output,args.compile_only),indent=2))
