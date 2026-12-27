"""Second-slot reward movement and equally weighted training-order contrasts."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from run_reciprocal_probe import (OUT, ROOT, build, displacement_y_um, export_snapshot, learned,
                                  load_reference, memory_score, score, setup, sides, verify)
from score_preference_extension import summarize

DEST = OUT.parent/"order_movement98"


def combine(first, second):
    if set(first) != set(range(6)) or set(first) != set(second):
        raise ValueError("Expected six matched seeds")
    rows = {s: dict(first=first[s], second=second[s], balanced=(first[s]+second[s])/2) for s in first}
    result = summarize(rows, "paired")
    result["passed"] = result["second"]["passed"] and result["balanced"]["passed"]
    return result


def run(exe, work, seed, p, labels, dest=DEST):
    folder = ROOT/"data/local/research98"/f"seed{seed}"
    spec = verify(folder)
    if spec["seed"] != seed:
        raise ValueError("Wrong seed")
    for name in spec["files"]:
        if name not in ("brain.olb", "brain.orn"):
            shutil.copyfile(folder/name, work/name)
    state = learned.cond._S
    ctx = learned._C["ctx"]
    values, rows = {}, []
    for group in ("A+", "B+"):
        x, y = state["odor_a"], state["odor_b"]
        if group == "B+":
            x, y = y, x
        plastic, stripped = learned.cond.train(ctx.network(seed), x, y, "paired", seed, reward_second=True)
        with np.load(OUT.parent/"reward_order98"/f"{seed}-{group}.npz") as saved:
            np.testing.assert_array_equal(plastic.km, saved["trained"])
            np.testing.assert_array_equal(plastic.km_initial, saved["naive"])
        for odor in ("A","B"):
            left, right = sides(state["odor_"+odor.lower()], labels)
            if odor == "A":
                np.testing.assert_array_equal(left, learned._C["a_left"])
                np.testing.assert_array_equal(right, learned._C["a_right"])
            prepared = dict(learned._C, a_left=left, a_right=right)
            export_snapshot(work/"brain.olb", prepared, p, seed, plastic, stripped)
            for sign in (1,-1):
                raw = subprocess.check_output([exe, work, "20000", str(sign*5000)])
                trace = np.frombuffer(raw, dtype=np.float64).reshape(20000,46)
                if not np.isfinite(trace).all():
                    raise ValueError("Nonfinite trajectory")
                v = displacement_y_um(trace)
                values[group, odor, sign] = v
                rows.append(dict(group=group, odor=odor, sign=sign, y_um=v,
                                 left=left.tolist(), right=right.tolist(),
                                 casts_ms=np.flatnonzero(trace[:,45]).tolist()))
    result = dict(seed=seed, rows=rows, score=memory_score(values))
    path = dest/f"{seed}.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2)
    print(seed, result["score"], flush=True)


def report():
    first, second = {}, {}
    for seed in range(6):
        first[seed] = score(seed, "paired")["reciprocal_um"]
        data = json.loads((DEST/f"{seed}.json").read_text())
        entries = {(r["group"],r["odor"],r["sign"]):r["y_um"] for r in data["rows"]}
        if data["seed"] != seed or len(data["rows"]) != 8 or memory_score(entries) != data["score"]:
            raise ValueError("Unmatched order readout")
        second[seed] = data["score"]["reciprocal_um"]
    return combine(first, second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(6), nargs="+")
    args = parser.parse_args()
    if not args.seeds:
        print(json.dumps(report(), indent=2))
    else:
        if os.environ.get("PYTHONHASHSEED") != "0":
            parser.error("Set PYTHONHASHSEED=0")
        ref, _, labels = load_reference()
        setup(ref["fit"], ref["parameters"])
        DEST.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            work = Path(tmp)
            exe = build(work)
            for seed in args.seeds:
                run(exe, work, seed, ref["parameters"], labels)
