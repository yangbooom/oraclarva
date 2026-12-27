"""Paired odor B physical readouts. Run disjoint seed lists in separate workers."""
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
from run_track_b import learned, setup, OUT
from track_d_controls import load_reference, memory_score

DEST = OUT.parent / "reciprocal98"
CONDITIONS = ("paired", "fictive_punishment", "learning_off")


def matched_score(a, b):
    return memory_score({(g, odor, sign): v for odor, pairs in (("A",a), ("B",b))
                         for (g, sign), v in pairs.items()})


def sides(ids, labels):
    left, right = (ids[labels[ids] % 4 == bit] for bit in (1,2))
    if len(ids) != 6 or len(set(ids)) != 6 or len(left)!=3 or len(right)!=3:
        raise ValueError("Odor B requires three receptors per side")
    return left, right


def read_trial(path, seed, condition, group, sign):
    row = json.loads(path.read_text())
    identity = tuple(row[k] for k in ("seed", "condition", "group", "sign", "odor"))
    if identity != (seed, condition, group, sign, "B") or not np.isfinite(row["y_um"]):
        raise ValueError(f"Invalid reciprocal trial {path}")
    return row["y_um"]


def score(seed, condition):
    a, b = {}, {}
    for i, (kind, job) in enumerate(json.loads((OUT/"manifest.json").read_text())["jobs"]):
        if kind != condition or job[0] != seed:
            continue
        r = json.loads((OUT/f"{i}.json").read_text())
        if (r["seed"],r["training"],r["group"],r["condition"]) != (seed,kind,*job[1:3]):
            raise ValueError("Unmatched reference")
        key = r["group"], 1 if r["condition"] == "plus_y" else -1
        a[key] = r["displacement_y_um"]
        path = DEST/condition/str(seed)/f"{key[0]}_{key[1]}.json"
        b[key] = read_trial(path, seed, condition, *key)
    return matched_score(a,b)


def run(exe, work, seed, condition, p, labels):
    folder = ROOT/"data/local/research98"/f"seed{seed}"
    spec = verify(folder)
    if spec["seed"] != seed:
        raise ValueError("Mismatched seed")
    for name in spec["files"]:
        if name not in ("brain.olb","brain.orn"):
            shutil.copyfile(folder/name, work/name)
    out = DEST/condition/str(seed)
    out.mkdir(parents=True, exist_ok=True)
    s = learned.cond._S
    left, right = sides(s["odor_b"], labels)
    ctx = learned._C["ctx"]
    for g in ("B+","A+"):
        x, y = s["odor_b"],s["odor_a"]
        if g == "A+":
            x, y = y, x
        plastic, stripped = learned.cond.train(ctx.network(seed), x, y, condition, seed)
        prepared = dict(learned._C, a_left=left, a_right=right)
        export_snapshot(work/"brain.olb", prepared, p, seed, plastic, stripped)
        for sign in (1,-1):
            path = out/f"{g}_{sign}.json"
            if path.exists():
                read_trial(path, seed, condition, g, sign)
                continue
            raw = subprocess.check_output([exe,work,"20000",str(sign*5000)])
            trace = np.frombuffer(raw, dtype=np.float64).reshape(20000,46)
            row = dict(seed=seed, group=g, sign=sign, condition=condition, odor="B",
                       y_um=displacement_y_um(trace), cast_steps=int(trace[:,45].sum()))
            if not np.isfinite(trace).all():
                raise ValueError("Nonfinite trajectory")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
    print(seed, condition, score(seed,condition), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(6), nargs="+", required=True)
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref, _, labels = load_reference()
    p = ref["parameters"]
    setup(ref["fit"], p)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        work = Path(tmp)
        exe = build(work)
        for condition in args.conditions:
            for seed in args.seeds:
                run(exe,work,seed,condition,p,labels)


if __name__ == "__main__":
    main()
