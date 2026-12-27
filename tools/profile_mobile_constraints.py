"""Group actual CPU time by solve workload on a Step 98 closed loop."""
import argparse
import bisect
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_native_research import build, compare_trace
from export_research_bundle import ROOT, verify


def summarize_samples(result):
    """Report leaf samples across the whole loop, never as inclusive solver timings."""
    if "pc_offsets" not in result:
        return
    import mujoco
    lib = next(Path(mujoco.__file__).parent.glob("libmujoco.*dylib"))
    symbols = subprocess.check_output(["nm","-n",lib],text=True)
    pairs = []
    for line in symbols.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields)==3 and fields[1].lower()=="t":
            pairs.append((int(fields[0],16),fields[2].removeprefix("_")))
    offsets = [address for address,_ in pairs]
    pcs = result.pop("pc_offsets")
    counts = Counter()
    for pc in pcs:
        i = bisect.bisect_right(offsets,pc)-1
        counts[pairs[i][1] if i>=0 else "other"] += 1
    keys = ("mju_cholUpdate", "mj_solPrimal", "mju_cholSolve", "PrimalEval",
            "mj_constraintUpdate_impl", "PrimalUpdateConstraint", "FactorizeHessian",
            "mj_fwdConstraint", "mj_jacSparse", "mjd_actuator_vel")
    result["whole_loop_samples"] = dict(total=len(pcs), leaf={k:counts[k] for k in keys if counts[k]})


def profile(folder,steps):
    spec = verify(folder)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), driver="research_constraint_probe")
        run = subprocess.run([exe,folder,str(steps)], capture_output=True)
        if run.returncode:
            raise RuntimeError(run.stderr.decode())
    result = json.loads(run.stderr)
    summarize_samples(result)
    trace = np.frombuffer(run.stdout,dtype=np.float64).reshape(steps,46)
    base = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98"
    with np.load(base/f"seed{spec['seed']}.npz") as z:
        parity = compare_trace(trace,z)
    for group in ("by_iterations","by_contacts","by_cholesky_update"):
        buckets = result[group].values()
        if (sum(b["calls"] for b in buckets)!=10*steps
                or abs(sum(b["cpu_us"] for b in buckets)-result["timers_us"]["constraint"])>1e-3):
            raise ValueError("inconsistent timer totals")
    return dict(seed=spec["seed"],body_sha256=spec["files"]["body.xml"], parity=parity, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    if not 1 <= args.steps <= 10000:
        parser.error("choose 1–10000 simulation ms")
    report = profile(args.bundle,args.steps)
    print(json.dumps(report,indent=2))
    if not report["parity"]["exact"]:
        raise SystemExit(1)
