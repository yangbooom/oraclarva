"""Run the 38-second JVM trial without any native timing or allocation hooks."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_android_touch_jni import build
from check_native_continuous import DEST, compare, decode
from export_android_conditioning import verify_training
from export_research_bundle import ROOT, digest


def summarize(row):
    n = np.asarray(row["ticks"], dtype=np.int64)
    dt = np.asarray(row["latency_ns"], dtype=np.int64)
    if (n.ndim != 1 or dt.shape != n.shape or n.sum() != 38000 or n[0] != 1
            or np.any(n < 1) or np.any(n > 50) or np.any(dt <= 0)):
        raise ValueError("Invalid 38 second trace")
    if row["adaptive"]:
        expected = np.minimum(np.clip(n[:-1]*10_000_000//dt[:-1], 1, 50), 38000-n.cumsum()[:-1])
        if not np.array_equal(n[1:], expected):
            raise ValueError("Incorrect JNI work budget")
    elif np.any(n != 1):
        raise ValueError("Expected single-step trace")
    seconds = dt.sum()*1e-9
    return dict(calls=len(n), jni_s=float(seconds), realtime=float(38/seconds),
                median_ticks=float(np.median(n)), over_10ms=int((dt>10_000_000).sum()),
                latency_p50_p95_ms=np.percentile(dt*1e-6, [50, 95]).tolist(),
                mean_ms_per_tick=float(seconds/38))


def run(previous):
    folder = ROOT / "data/local/conditioning98/android-dual/seed0"
    spec = verify_training(folder)
    if (spec["group"] != "A+" or spec["training"] != "paired" or
            digest(folder/"manifest.json") != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b"):
        raise ValueError("Expected original A+ training bundle")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = build(Path(tmp), "ResearchLatencyProbe", allocation_profile=False, implicit=True)
        proc = subprocess.run([*cmd, folder, "1"], capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode()[-500:])
    single, adaptive = map(json.loads, proc.stderr.splitlines())
    ref = json.loads((DEST/"0/1_A+_1.json").read_text())
    parity = compare(decode(proc.stdout, 3066, (222,48), 0, "A+", True, 1), ref)
    old = json.loads(previous.read_text())
    if (not parity["exact"] or not old["implicit"] or single["adaptive"] or not adaptive["adaptive"]
            or old["host"]["manifest_sha256"] != digest(folder/"manifest.json")
            or old["frames"] != single["frames"] or adaptive["frames"] != "matched"):
        raise ValueError("Snapshot or frame mismatch")
    for row in (single, adaptive):
        row["summary"] = summarize(row)
    return dict(parity=parity, single=single, adaptive=adaptive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    print(json.dumps(run(parser.parse_args().previous)))
