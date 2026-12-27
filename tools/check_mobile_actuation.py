"""Compare specialized actuator dynamics against mj_fwdActuation in alternating blocks."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_native_research import ROOT, build, verify, compare_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-derivative", action="store_true", help="Compare full derivative assembly on specialized actuators")
    parser.add_argument("--zero-rows", action="store_true", help="Dense baseline vs exact zero derivative rows omitted")
    args = parser.parse_args()
    if args.zero_rows:
        args.dense_derivative=True
    bundle = ROOT/"data/local/research98/seed0"
    if verify(bundle)["seed"] != 0:
        raise ValueError("expected seed zero")
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), driver="research_control_clamp", actuation_test=True, dense_derivative=args.dense_derivative, zero_rows=args.zero_rows)
        run = subprocess.run([exe,bundle,bundle,"40"],capture_output=True)
        if run.returncode:
            raise RuntimeError(run.stderr.decode())
    times = np.asarray(json.loads(run.stderr))
    trace = np.frombuffer(run.stdout, dtype=np.float64).reshape(10000,46)
    path = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz"
    with np.load(path) as ref:
        parity = compare_trace(trace,ref)
    if not parity["exact"] or times.shape != (40,2):
        raise ValueError("reference mismatch")
    print(json.dumps(dict(zero_rows=args.zero_rows, dense_derivative=args.dense_derivative,
                          derivative_audit=args.dense_derivative and "ORACLARVA_AUDIT_DERIVATIVE" in os.environ,
                          parity=parity,total_s=times.sum(axis=0).tolist(),
                          faster=int(sum(times[:,1]<times[:,0])), blocks_s=times.tolist())))


if __name__ == "__main__":
    main()
