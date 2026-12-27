"""One serial, unpaced host JVM indexed trial. No Android device involved."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from build_android_host_bridge import ROOT, jdk_home
from check_android_bilateral import PANEL, expected_panel


def summarize(row, expected):
    if row["indexed_bilateral"] != expected["indexed_bilateral"]:
        raise ValueError("changed frame or cast events")
    for side in ("left", "right"):
        if not 0 <= row[f"odor_{side}_max_abs"] <= 1e-12:
            raise ValueError("incorrect display odor")
    result = {}
    for name in ("advance", "refresh", "validate"):
        values = np.asarray(row[name])
        if values.shape != (20000,) or values.dtype.kind not in "iu" or np.any(values <= 0):
            raise ValueError("invalid timing series")
        steady = values[2000:]
        result[name] = dict(total_ms=float(steady.sum()/1e6),
                            p50_p95_us=np.percentile(steady/1e3, [50, 95]).tolist())
    result["jni_realtime"] = 18000 / result["advance"]["total_ms"]
    result["refresh_to_advance"] = result["refresh"]["total_ms"]/result["advance"]["total_ms"]
    return result


def run(build, case="A+/B/1"):
    jdk = jdk_home()/"bin"
    package = Path("org/oraclarva/mobile")
    local = ROOT/"data/local"
    panel = expected_panel(PANEL)
    if case not in panel:
        raise ValueError("unknown indexed case")
    expected = panel[case]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([jdk/"javac", "--release", "17", "-d", tmp,
                        ROOT/"android/app/src/debug/java"/package/"IndexedProbe.java",
                        ROOT/"tools/android_host_bridge"/package/"IndexedLatency.java"], check=True)
        raw = subprocess.check_output([jdk/"java", "-XX:ActiveProcessorCount=1",
               f"-Djava.library.path={build.resolve(strict=True)}", "-cp", tmp,
               "org.oraclarva.mobile.IndexedLatency", local/"conditioning98/android-dual/seed0",
               tmp, local/"indexed-playback-assets/indexed98", expected["group"], expected["odor"],
               str(expected["sign"])])
    row = json.loads(raw)
    return dict(case=case, warmup_ms=2000, summary=summarize(row, expected), measurements=row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", default="A+/B/1", choices=sorted(expected_panel(PANEL)))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    result = run(args.build, args.case)
    with args.output.open("x") as stream:
        json.dump(result, stream)
    print(json.dumps(result["summary"], indent=2))
