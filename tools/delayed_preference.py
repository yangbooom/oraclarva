"""Exploratory 40 s extension of the preregistered 20 s odor A readout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from check_native_research import build, displacement_y_um
from export_research_bundle import ROOT, verify
from export_trained_brain import export_snapshot
from run_track_b import OUT, learned, setup
from track_d_controls import load_reference

DEST = OUT.parent / "delayed98"
KINDS = ("paired", "fictive_punishment")


def measure(trace, expected):
    if trace.shape != (40000, 46) or not np.isfinite(trace).all():
        raise ValueError("Invalid extended trace")
    y20 = displacement_y_um(trace[:20000])
    if y20 != expected:
        raise ValueError(f"Original prefix mismatch {y20} vs {expected}")
    return dict(y20=y20, y40=displacement_y_um(trace),
                casts_ms=np.flatnonzero(trace[:, 45]).tolist(),
                a5_ms=np.flatnonzero(trace[:, 43]).tolist())


def run(exe, work, seed, kind, p, *, destination=DEST, steps=40000, intervention=None,
        readout=measure):
    folder = ROOT/"data/local/research98"/f"seed{seed}"
    spec = verify(folder)
    if spec["seed"] != seed:
        raise ValueError("Seed mismatch")
    for name in spec["files"]:
        if name not in ("brain.olb", "brain.orn"):
            shutil.copyfile(folder/name, work/name)
    if intervention is not None:
        intervention(work)
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    s = learned.cond._S
    for group in ("A+", "B+"):
        x, y = s["odor_a"], s["odor_b"]
        if group == "B+":
            x, y = y, x
        net = learned._C["ctx"].network(seed)
        plastic, stripped = learned.cond.train(net, x, y, kind, seed)
        export_snapshot(work/"brain.olb", learned._C, p, seed, plastic, stripped)
        for direction, sign in (("plus_y", 1), ("minus_y", -1)):
            i, = [i for i, (name, job) in enumerate(jobs)
                  if name == kind and job[:3] == [seed, group, direction]]
            ref = json.loads((OUT/f"{i}.json").read_text())
            key = dict(seed=seed, training=kind, group=group, condition=direction)
            if not key.items() <= ref.items():
                raise ValueError("Invalid reference identity")
            path = destination/f"{i}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if not key.items() <= row.items() or row["y20"] != ref["displacement_y_um"] or not np.isfinite(row.get("y40", row.get("cut_um"))):
                    raise ValueError(path)
                continue
            raw = subprocess.check_output([exe, work, str(steps), str(sign*5000)])
            trace = np.frombuffer(raw, dtype=np.float64).reshape(steps, 46)
            row = readout(trace, ref["displacement_y_um"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(**key, **row)))
            tmp.replace(path)
            print(i, key, row["y20"], row.get("y40", row.get("cut_um")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(6), nargs="+", required=True)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0")
    ref, _, _ = load_reference()
    p = ref["parameters"]
    setup(ref["fit"], p)
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        work = Path(tmp)
        exe = build(work)
        for seed in args.seeds:
            for kind in KINDS:
                run(exe, work, seed, kind, p)
