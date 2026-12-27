"""Run serial paired Dense JNI startup checks using two independently linked host builds."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from build_android_host_bridge import ROOT, jdk_home


def check(folder, reference):
    times = np.loadtxt(folder/"pairs.csv", delimiter=",", dtype=np.int64).reshape(3, 2000, 4)
    with np.load(reference) as source:
        frames = source["frames"][:2000]
    if frames.shape != (2000, 71) or not np.isfinite(frames).all():
        raise ValueError("invalid reference")
    for i, trial in enumerate(times):
        if (np.any(trial[:, 0] != i) or not np.array_equal(trial[:, 1], np.arange(2000))
                or np.any(trial[:, 2:] <= 0)):
            raise ValueError("invalid time series")
        if (folder/f"frames{i}.bin").read_bytes() != frames.astype("<f8").tobytes():
            raise ValueError("reference mismatch")
    for n in (1000, 2000):
        totals = times[:, :n, 2:].sum(axis=1) / 1e6
        print(n, "ticks, ref/test ms", totals, "pooled savings %", 100*(1-totals[:,1].sum()/totals[:,0].sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    package = Path("org/oraclarva/mobile")
    jdk = jdk_home()/"bin"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([jdk/"javac", "--release", "17", "-d", tmp,
                        ROOT/"android/app/src/debug/java"/package/"IndexedProbe.java",
                        ROOT/"tools/android_host_bridge"/package/"IndexedShort.java"], check=True)
        with (output/"pairs.csv").open("x") as stream:
            subprocess.run([jdk/"java", "-XX:ActiveProcessorCount=1",
                            f"-Djava.library.path={args.baseline.resolve()}", "-cp", tmp,
                            "org.oraclarva.mobile.IndexedShort", args.candidate.resolve(), tmp],
                           cwd=ROOT, stdout=stream, check=True)
        for i in range(3):
            path = Path(tmp)/f"frames{i}.bin"
            (output/path.name).write_bytes(path.read_bytes())
    check(output, args.reference)
