"""Reconstruct 24 crossed Step 98 training graphs, without rerunning movement."""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import track_d_controls as d
from export_mobile_brain import export_graph

OUT = d.STEP.parent/"crossed_weights98"
KEYS = ("1A", "1B", "2A", "2B")


def loss(before, after):
    delta = np.abs(before)-np.abs(after)
    if not np.isfinite(delta).all() or np.any(delta < 0) or np.any(before*after < 0):
        raise ValueError("unexpected growth or sign change")
    total = float(np.abs(before).sum())
    return dict(edges=int(np.count_nonzero(before)), changed=int(np.count_nonzero(delta)),
                before_mv=total, lost_mv=float(delta.sum()),
                pct=float(100*delta.sum()/total) if total else None)


def contrasts(a1, b1, a2, b2):
    ab, ba = a1-b2, a2-b1
    direction = "none"
    for name, sign in (("A", 1), ("B", -1)):
        if all(len(x) == 6 and (x*sign > 0).sum() >= 5 and x.mean()*sign > 0 for x in (ab, ba)):
            direction = name
    return dict(ab=ab.tolist(), ba=ba.tolist(), balanced=((ab+ba)/2).tolist(),
                balanced_mean=float(((ab+ba)/2).mean()), slot_mean=float(((ab-ba)/2).mean()),
                direction=direction)


def groups(ctx, net, mbon):
    with tarfile.open(ctx.fit.SNAPSHOT) as arc:
        raw = json.load(arc.extractfile("annotations_for_skeletons.json"))
    indices = defaultdict(list)
    for j, i in enumerate(mbon):
        labels = [raw["annotations"][str(a["id"])] for a in raw["skeletons"][net.skids[i]]]
        name, = [label[5:] for label in labels if re.fullmatch(r"MBON-[a-z][0-9]+", label)]
        indices["type_"+name].append(j)
        indices[name[0] if name[0] in "abcdefghijk" else name].append(j)
        indices["all"].append(j)
    return dict(indices)


def training(ref, ctx, state, seed, tmp):
    net = ctx.network(seed)
    kc, mb = state["kc"], state["mbon"]
    matrices = {"initial": net.weights[kc][:, mb].toarray()}
    hashes = {}
    for slot, root in enumerate(("indexed_memory98", "indexed_second98"), 1):
        row = json.loads((d.STEP.parent/root/f"intact/paired/{seed}.json").read_text())
        if (row["arm"], row["condition"], row["seed"], row.get("reward_slot", 1), row["step98"], row["fit"]) != (
                "intact", "paired", seed, slot, d.digest(d.STEP), d.digest(d.ROOT/ref["fit"])):
            raise ValueError("wrong reference")
        for g in ("A+", "B+"):
            key = str(slot)+g[0]
            trained, count = d.train_memory(net, ctx, state, seed, g, "paired", second=slot == 2)
            export_graph(tmp, trained, ctx.background_hz, ctx.background_mv, seed)
            hashes[key] = d.digest(tmp)
            saved = [r for r in row["trials"] if r["group"] == g]
            if len(saved) != 4 or {(r["odor"], r["sign"], r["graph"]) for r in saved} != {
                    (o, k, hashes[key]) for o in "AB" for k in (-1, 1)}:
                raise ValueError("training hash mismatch")
            matrices[key] = trained.weights[kc][:, mb].toarray()
            if count != row["changed_weights"][g] or count != loss(matrices["initial"], matrices[key])["changed"]:
                raise ValueError("change outside KC->MBON or incorrect reference")
    return matrices, hashes


def summarize(rows, indices):
    report = {}
    for label, cols in indices.items():
        stats = []
        for mats in rows:
            before = mats["initial"][:, cols]
            values = {k: loss(before, mats[k][:, cols]) for k in KEYS}
            for order, a, b in (("AB", "1A", "2B"), ("BA", "2A", "1B")):
                values["shared_"+order] = int(np.count_nonzero(
                    (before != mats[a][:, cols]) & (before != mats[b][:, cols])))
            stats.append(values)
        valid = all(row["1A"]["before_mv"] > 0 for row in stats)
        result = contrasts(*(np.array([row[k]["pct"] for row in stats]) for k in KEYS)) if valid else None
        report[label] = dict(rows=stats, comparison=result)
    return report


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    ref, ctx, _ = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    state = d.cond._S
    base = ctx.state["base"]
    if base.skids != state["state"]["base"].skids:
        raise ValueError("identity mismatch")
    indices = groups(ctx, base, state["mbon"])
    OUT.mkdir()
    rows, hashes = [], []
    with TemporaryDirectory() as tmp:
        for s in range(6):
            matrices, sha = training(ref, ctx, state, s, Path(tmp)/"brain.olb")
            rows.append(matrices)
            hashes.append(sha)
            np.savez_compressed(OUT/f"seed{s}.npz", **matrices)
            print(s, "verified", flush=True)
    meta = dict(graphs=hashes, columns=indices,
                kc=[base.skids[i] for i in state["kc"]], mbon=[base.skids[i] for i in state["mbon"]])
    (OUT/"manifest.json").write_text(json.dumps(meta, indent=2))
    report = summarize(rows, indices)
    (OUT/"report.json").write_text(json.dumps(report, indent=2))
    print({k: v["comparison"]["direction"] if v["comparison"] else None for k, v in report.items()})


if __name__ == "__main__":
    main()
