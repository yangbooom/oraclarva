"""Isolated host-only ABBA test. Reject any change to poses or events."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from check_native_research import build, compare_trace
from export_research_bundle import ROOT, verify


def main():
    folder = ROOT / "data/local/research98/seed0"
    spec = verify(folder)
    if spec["seed"] != 0:
        raise ValueError("Expected seed zero")
    base = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98"
    with tempfile.TemporaryDirectory() as tmp, np.load(base / "seed0.npz") as reference:
        path = Path(tmp)
        trial = path / "trial"
        trial.mkdir()
        for name in spec["files"]:
            shutil.copyfile(folder/name, trial/name)
        body = trial / "body.xml"
        xml = body.read_text()
        if xml.count("<option ") != 1 or "iterations=" in xml:
            raise ValueError("Expected the original solver configuration")
        # 7 is the largest cap predicting >13.45% fewer iterations in the old histogram.
        body.write_text(xml.replace("<option ", '<option iterations="7" '))
        exe = build(path, profile=True, implicit_test=True)
        original = None
        runs = []
        for candidate in (False, True, True, False):
            result = subprocess.run([exe, trial if candidate else folder, "10000"],
                                    capture_output=True, check=True)
            trace = np.frombuffer(result.stdout, dtype=np.float64).reshape(10000, 46)
            if original is None:
                original = trace
            diff = trace.view(np.uint64) != original.view(np.uint64)
            first = np.argwhere(diff)
            parity = compare_trace(trace, reference)
            if not candidate and (len(first) or not parity["exact"]):
                raise ValueError("Unstable control")
            lines = result.stderr.decode().splitlines()
            stats = json.loads(next(line for line in lines if line.startswith("{")))
            if stats["substeps"] != 100000:
                raise ValueError("Unexpected physics clock")
            runs.append(dict(cap=7 if candidate else None, wall_s=float(lines[0].split()[2]),
                             constraint_s=stats["mujoco_us"]["constraint"]/1e6,
                             first_ms_field=first[0].tolist() if len(first) else None,
                             changed_xyz=int(diff[:, :39].sum()), changed_events=int(diff[:, 39:].sum()),
                             python=parity))
        print(json.dumps(dict(body_sha256=spec["files"]["body.xml"], runs=runs,
                              equivalent=all(r["first_ms_field"] is None and r["python"]["exact"] for r in runs))))


if __name__ == "__main__":
    main()
