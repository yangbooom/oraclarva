"""Paired Step 98 host experiments. With no option, compare zero and absent torque."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_mobile_control_clamp import ROOT, build, compare_trace, summarize, verify


def run(folder, vertical=False, two_site=False, fused=False, direct=False, implicit=False):
    if "ORACLARVA_AUDIT_FORCE" in os.environ:
        raise ValueError("Force audit cannot be enabled during timing")
    spec = verify(folder)
    if spec["seed"] != 0:
        raise ValueError("This paired test uses Step 98 seed 0")
    if implicit and (
        spec["files"]["body.xml"] != "57dc9e3b5c77956a5aaa8801a37fb50bdef4f6d4e8a1196ae5a45f17ebd483f1"
        or spec["files"]["body.params"] != "14dd14587bb30bf3c08318f12f482fdcd3ad35c518df16250550a5089c7ff0bb"
    ):
        raise ValueError("Implicit derivative probe requires the original Step 98 physics")
    ref_file = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz"
    trials = []
    with tempfile.TemporaryDirectory() as tmp, np.load(ref_file) as ref:
        exe = build(Path(tmp), driver="research_control_clamp",
                    null_torque_test=not (vertical or two_site or fused or direct or implicit),
                    implicit_test=implicit, fused_test=fused, direct_test=direct, two_site_test=two_site,
                    vertical_force_test=vertical)
        if vertical:
            audit = subprocess.run([exe, folder, folder, "2"], capture_output=True,
                                   env=dict(os.environ, ORACLARVA_AUDIT_FORCE="1"))
            if audit.returncode:
                raise RuntimeError(audit.stderr.decode()[-500:])
        for _ in range(2):
            result = subprocess.run([exe, folder, folder, "40"], capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr.decode()[-500:])
            pairs = json.loads(result.stderr)
            parity = compare_trace(np.frombuffer(result.stdout, np.float64).reshape(10000, 46), ref)
            if len(pairs) != 40 or not parity["exact"] or verify(folder) != spec:
                raise ValueError("Model, trial or parity mismatch")
            trials.append(dict(**summarize(pairs), parity=parity, pairs_s=pairs,
                               trace_sha256=hashlib.sha256(result.stdout).hexdigest()))
    if trials[0]["trace_sha256"] != trials[1]["trace_sha256"]:
        raise ValueError("Repeat mismatch")
    return dict(implicit=implicit, direct=direct, fused=fused, two_site=two_site, vertical_force=vertical, seed=0, body_sha256=spec["files"]["body.xml"], trials=trials,
                faster=(all(t["change_pct"] <= -10 for t in trials) if two_site else
                        all(t["change_pct"] <= -1 for t in trials) if vertical or fused or direct or implicit else
                        all(t["change_pct"] < 0 and t["paired_wins"] > 20 for t in trials)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--implicit", action="store_true", help="Test specialized implicitfast velocity derivatives")
    mode.add_argument("--direct", action="store_true", help="Keep separate loops, skip scratch copies")
    mode.add_argument("--fused", action="store_true", help="Compare two-site and fused two-site kernels")
    mode.add_argument("--two-site", action="store_true", help="Use two-site tendons in the live loop")
    mode.add_argument("--vertical", action="store_true", help="Test direct vertical Jacobian instead")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.vertical, args.two_site, args.fused, args.direct, args.implicit)))
