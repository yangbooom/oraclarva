"""Timed breakdown of the integrated two-site host path, including parity."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_native_research import ROOT, build, verify, compare_trace

folder = ROOT / "data/local/research98/seed0"
names = ["kinematics", "geometry", "jacobian", "copy", "inertia", "contacts_constraints",
         "transmission", "velocity_sensors"]


def main():
    spec = verify(folder)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), profile=True, two_site_test=True)
        result = subprocess.run([exe, folder, "10000"], capture_output=True, check=True)
    lines = result.stderr.decode().splitlines()
    with np.load(ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz") as ref:
        parity = compare_trace(np.frombuffer(result.stdout, np.float64).reshape(10000, 46), ref)
    if not parity["exact"] or verify(folder) != spec or not lines[-1].startswith("two_site_us "):
        raise ValueError("Failed parity or timer validation")
    print(json.dumps(dict(body=spec["files"]["body.xml"], parity=parity, wall_s=float(lines[0].split()[2]),
                          stages_s=dict(zip(["brain","cast","axial","muscles","body"],
                                            map(float,lines[1].split()[-5:]),strict=True)),
                          timers=json.loads(lines[2]),
                          two_site_us=dict(zip(names,map(float,lines[-1].split()[1:]),strict=True))),indent=2))


if __name__ == "__main__":
    main()
