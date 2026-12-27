"""Exact two-site tendon scratch kernel and paired timings at live Step 98 poses."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_native_research import ROOT, build, compare_trace, verify


def summarize(times):
    if times.shape != (1000, 4) or not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("Missing or invalid tendon samples")
    return dict(columns=["mj_tendon", "geometry", "jacobian", "combined"],
                median_us=np.median(times, axis=0).tolist(),
                mean_us=times.mean(axis=0).tolist(),
                p95_us=np.percentile(times, 95, axis=0).tolist(),
                faster_poses=int(np.sum(times[:, 3] < times[:, 0])),
                projected_saving_s=float((times[:, 0]-times[:, 3]).mean()*.1))


def run(folder):
    spec = verify(folder)
    if spec["seed"] != 0:
        raise ValueError("Expected seed 0")
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), driver="research_tendon_probe")
        proc = subprocess.run([exe, folder], capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode()[-500:] or "Nonmatching two-site model or samples")
    times = np.loadtxt(io.BytesIO(proc.stderr))
    trace = np.frombuffer(proc.stdout, np.float64).reshape(10000, 46)
    with np.load(ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz") as ref:
        parity = compare_trace(trace, ref)
    if not parity["exact"] or verify(folder) != spec:
        raise ValueError("Trajectory or input changed")
    return dict(seed=0, body_sha256=spec["files"]["body.xml"], parity=parity,
                trace_sha256=hashlib.sha256(proc.stdout).hexdigest(),
                substeps=100000, summary=summarize(times), timings_us=times.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder)))
