"""Equal-duration associative controls using the Step 98 native body."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from check_native_research import build, displacement_y_um
from export_mobile_brain import export_channels, export_graph
from export_research_bundle import ROOT, digest, verify
import track_d_controls as d

DEST = d.STEP.parent/"equal_memory98"


def checked(rows, kind):
    values = {(r["group"],r["odor"],r["sign"]):r["displacement_y_um"] for r in rows}
    if len(rows) != len(values):
        raise ValueError("Duplicate movement")
    score = d.memory_score(values)
    if kind == "learning_off" and any(values["A+", o, s] != values["B+", o, s]
                                       for o in ("A","B") for s in (-1,1)):
        raise ValueError("Off groups diverged")
    return score


def run(exe, work, ref, ctx, labels, arm, seed, kind, *, dest=DEST, save_trace=False, second=False):
    source = ROOT/"data/local/research98"/f"seed{seed}"
    spec = verify(source)
    if spec["seed"] != seed:
        raise ValueError("Wrong body")
    for name in spec["files"]:
        if name not in ("brain.olb","brain.orn"):
            shutil.copyfile(source/name, work/name)
    p = ref["parameters"]
    steer = d.crawl.nav.steering_groups(ctx)
    net = ctx.network(seed)
    state = d.cond._S
    if state["state"]["base"].skids != net.skids:
        raise ValueError("Reordered neurons")
    rows, changes = [], {}
    for group in ("A+", "B+"):
        trained, changes[group] = d.train_memory(net, ctx, state, seed, group, kind, second=second)
        export_graph(work/"brain.olb", trained, ctx.background_hz, ctx.background_mv, seed)
        graph = digest(work/"brain.olb")
        if kind == "learning_off" and arm == "intact" and graph != spec["files"]["brain.olb"]:
            raise ValueError("Off graph mismatch")
        for odor in ("A","B"):
            ids = state["odor_"+odor.lower()]
            left, right = (np.sort(ids[(labels[ids] % 4) == bit]) for bit in (1,2))
            if len(left) != 3 or len(right) != 3 or len(set(ids)) != 6:
                raise ValueError("Unexpected receptors")
            channels = SimpleNamespace(state=dict(odor_left=left, odor_right=right), groups=ctx.groups)
            export_channels(work/"brain.orn", channels, steer, p, seed)
            for sign in (-1,1):
                raw = subprocess.check_output([exe, work, "20000", str(sign*d.GRADIENT)])
                trace = np.frombuffer(raw, dtype=np.float64).reshape(20000,46)
                if not np.isfinite(trace).all():
                    raise ValueError("Invalid trajectory")
                if save_trace:
                    folder = dest/arm/kind/f"seed{seed}"
                    folder.mkdir(parents=True,exist_ok=True)
                    name = f"{odor}_{sign}.npz"
                    if kind == "learning_off" and group == "B+":
                        with np.load(folder/("A+"+name)) as other:
                            np.testing.assert_array_equal(other["trace"],trace)
                    np.savez_compressed(folder/(group+name),trace=trace)
                rows.append(dict(group=group, odor=odor, sign=sign, graph=graph,
                                 channels=digest(work/"brain.orn"), displacement_y_um=displacement_y_um(trace)))
    result = dict(arm=arm, seed=seed, condition=kind, trials=rows, changed_weights=changes,
                  step98=digest(d.STEP), fit=spec["fit"], score=checked(rows, kind))
    if second:
        result["reward_slot"] = 2
    folder = dest/arm/kind
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)
    print(arm, seed, kind, result["score"], flush=True)


def check_inputs(rows):
    channels, graphs = {}, {}
    for r in rows:
        if channels.setdefault(r["odor"], r["channels"]) != r["channels"]:
            raise ValueError("Odor input differs between probes")
        if graphs.setdefault(r["group"], r["graph"]) != r["graph"]:
            raise ValueError("Trained network differs between probes")
    if len(set(channels.values())) != 2:
        raise ValueError("Expected two distinct sensory inputs")
    return channels


def specific(panels):
    if set(panels) != {"intact", *d.SHUFFLES}:
        raise ValueError("Missing network controls")
    return panels["intact"]["passed"] and not any(panels[k]["passed"] for k in d.SHUFFLES)


def report(arm, dest=DEST):
    rows = []
    for seed in range(6):
        inputs = {}
        for kind in d.MEMORY_CONDITIONS:
            row = json.loads((dest/arm/kind/f"{seed}.json").read_text())
            if (row["arm"], row["seed"], row["condition"], row["step98"], row["fit"]) != (
                    arm, seed, kind, digest(d.STEP), digest(ROOT/json.loads(d.STEP.read_text())["fit"])):
                raise ValueError("Wrong control")
            if row["score"] != checked(row["trials"], kind):
                raise ValueError("Inconsistent score")
            if kind == "learning_off" and row["changed_weights"] != {"A+":0, "B+":0}:
                raise ValueError("Off weights changed")
            channels = check_inputs(row["trials"])
            if inputs and inputs != channels:
                raise ValueError("Different receptor order or input streams across training")
            inputs = channels
            if kind == "learning_off" and len({t["graph"] for t in row["trials"]}) != 1:
                raise ValueError("Different control graphs")
            rows.append(row)
    return d.memory_panel(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("intact", *d.SHUFFLES), default="intact")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--jobs", type=int, nargs="+", choices=range(18))
    args = parser.parse_args()
    if args.compare:
        if args.jobs:
            parser.error("Comparison reads completed results only")
        panels = {arm: report(arm) for arm in ("intact", *d.SHUFFLES)}
        print(json.dumps(dict(panels=panels, specific_in_panel=specific(panels)), indent=2))
    elif args.jobs:
        if os.environ.get("PYTHONHASHSEED") != "0":
            parser.error("Set PYTHONHASHSEED=0")
        ref, ctx, labels = d.load_reference()
        d.cond._setup(ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
        if args.arm != "intact":
            ctx = d.shuffled_context(ctx, labels, args.arm)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            exe = build(work)
            for job in args.jobs:
                run(exe, work, ref, ctx, labels, args.arm, job%6, d.MEMORY_CONDITIONS[job//6])
    else:
        print(json.dumps(report(args.arm)))
