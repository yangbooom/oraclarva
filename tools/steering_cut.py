"""Isolate the remaining contralateral steering path in Step 98."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import tempfile

import numpy as np

from delayed_preference import KINDS, OUT, build, displacement_y_um, load_reference, run, setup

DEST = OUT.parent/"steering_cut98"


def cut(raw):
    lines = raw.splitlines(keepends=True)
    if lines[3].split()[:2] != ["0.0", "4e-10"] or float(lines[4].split()[4]) != 0:
        raise ValueError("Not Step 98 steering")
    lines[3] = lines[3].replace("4e-10", "0.0", 1)
    return "".join(lines)


def intervene(work):
    path = work/"cast"
    path.write_text(cut(path.read_text()))


def readout(trace, expected):
    if trace.shape != (20000, 46) or not np.isfinite(trace).all():
        raise ValueError("Invalid trace")
    return dict(y20=expected, cut_um=displacement_y_um(trace),
                casts_ms=np.flatnonzero(trace[:,45]).tolist())


def report(kind):
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    rows = {}
    for i, (name, args) in enumerate(jobs):
        if name != kind:
            continue
        row = json.loads((DEST/f"{i}.json").read_text())
        ref = json.loads((OUT/f"{i}.json").read_text())
        if [row[k] for k in ("training", "seed", "group", "condition")] != [kind, *args[:3]]:
            raise ValueError("Mismatched trial")
        if row["y20"] != ref["displacement_y_um"] or not np.isfinite(row["cut_um"]):
            raise ValueError("Invalid reference")
        rows[tuple(args[:3])] = row
    def m4(seed, key):
        def y(group):
            return rows[seed,group,"plus_y"][key]-rows[seed,group,"minus_y"][key]
        return y("A+")-y("B+")
    a, b = ([m4(s, k) for s in range(6)] for k in ("y20", "cut_um"))
    print(kind, a, b, sum(abs(y)<abs(x)/2 for x,y in zip(a,b)),
          mean(map(abs,a)), mean(map(abs,b)),
          "same final y", sum(r["y20"] == r["cut_um"] for r in rows.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(6), nargs="+")
    args = parser.parse_args()
    if not args.seeds:
        for kind in KINDS:
            report(kind)
    else:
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
                    run(exe, work, seed, kind, p, destination=DEST, steps=20000,
                        intervention=intervene, readout=readout)
