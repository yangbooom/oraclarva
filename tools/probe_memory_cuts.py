"""Serial, paired post-training edge cuts on archived Step 98 odor histories."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from statistics import mean
from types import SimpleNamespace

from probe_memory_transfer import ROOT, intensity, learned, research_baseline, setup

CELLS = {
    "CN-33": ("14000746", "16699958"), "MBON-m1": ("17016974", "4022539"),
    "BN": ("7026287", "7980369"), "BR": ("5745929", "16617920"),
    "ipsigoro": ("3979181", "5794678"), "PDM-DN": ("6446394", "5462159"),
}
CUTS = {"BN": list(zip(CELLS["BN"], reversed(CELLS["ipsigoro"]))),
        "BR": [(i, j) for i in CELLS["BR"] for j in CELLS["PDM-DN"]]}
ARM = "fictive_punishment"


def cut(net, edges):
    w = net.weights.copy()
    for a, b in edges:
        i, j = net.index[a], net.index[b]
        if not w[i, j]:
            raise ValueError("missing or duplicate edge")
        w[i, j] = 0.
    w.eliminate_zeros()
    if (net.weights != w).nnz != len(edges):
        raise ValueError("unexpected changed weights")
    return replace(net, weights=w)


def score(base, lesion):
    if len(base) != 6 or len(lesion) != 6:
        raise ValueError("incomplete comparisons")
    reduction = [mean(map(abs, a)) - mean(map(abs, b)) for a, b in zip(base, lesion)]
    count = sum(x > 0 for x in reduction)
    return dict(reduction=reduction, mean=mean(reduction), count=count,
                passed=count >= 5 and mean(reduction) > 0)


def probe(ctx, seed, net, params, groups):
    loop = learned.nav.BrainLoop(ctx, seed, learned._C["steer"], params["orn_max_hz"], (),
                                 params["transducer_hz"], params["transducer_kw"])
    loop.brain = learned.BrainStepper(net, seed=seed, background_hz=ctx.background_hz,
                                     background_weight_mv=ctx.background_mv)
    loop.left_orn, loop.right_orn = learned._C["a_left"], learned._C["a_right"]
    bins = []
    before = loop.brain.total_counts.copy()
    for step in range(4000):
        level = intensity(step)
        loop.descending(step * .001, .001, SimpleNamespace(left_intensity=level, right_intensity=level))
        if step % 1000 == 999:
            counts = loop.brain.total_counts - before
            bins.append({name: float(counts[ids].mean()) for name, ids in groups.items()})
            before = loop.brain.total_counts.copy()
    values = {k: (bins[1][k]+bins[2][k])/2 for k in groups}
    return dict(bins_hz=bins, valence=values["app"] - values["av"], **values)


def verify(old, new):
    for k, v in old.items():
        if k == "bins_hz":
            if len(v) != 4 or any(row[key] != new[k][t][key]
                                  for t, row in enumerate(v) for key in row):
                raise ValueError("archived bins mismatch")
        elif v != new[k]:
            raise ValueError(f"archive mismatch {k}")


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct-bu", action="store_true")
    direct = parser.parse_args().direct_bu
    cells, cuts = dict(CELLS), CUTS
    targets = ("ipsigoro", "PDM-DN")
    if direct:
        cells["BU"] = ("1678567", "6153877")
        cuts = {"m1_BU": list(zip(cells["MBON-m1"], reversed(cells["BU"])))}
        targets = ("BU",)
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"], ref["parameters"])
    ctx, state = learned._C["ctx"], learned.cond._S
    base = ctx.state["base"]
    groups = {i: base.ids([i]) for ids in cells.values() for i in ids}
    groups.update({name: base.ids(ids) for name, ids in cells.items()})
    groups.update(orn_left=learned._C["a_left"], orn_right=learned._C["a_right"], kc=state["kc"],
                  app=state["mbon"][state["app_local"]], av=state["mbon"][state["av_local"]])
    groups.update(learned._C["steer"])
    path = ROOT / "memory_transfer98" / f"{ARM}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    archive = {(r["seed"], r["group"]): r for r in rows}
    if len(archive) != 12 or len(rows) != 12:
        raise ValueError("archive cardinality")
    out = ROOT / ("memory_bu98" if direct else "memory_cuts98") / ARM
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cuts=cuts,
                    cells_left_right=cells, fit=ref["fit"])
    (out/"protocol.json").write_text(json.dumps(manifest, indent=2))
    trials = {}
    with (out/"trials.jsonl").open("x") as f:
        for s in range(6):
            for g in ("A+", "B+"):
                x, y = state["odor_a"], state["odor_b"]
                if g == "B+":
                    x, y = y, x
                plastic, stripped = learned.cond.train(ctx.network(s), x, y, ARM, s)
                net = plastic.bake(stripped)
                for arm in ("intact", *cuts):
                    test = net if arm == "intact" else cut(net, cuts[arm])
                    row = dict(seed=s, group=g, condition=ARM, cut=arm,
                               **probe(ctx, s, test, ref["parameters"], groups))
                    if arm == "intact":
                        verify(archive[s, g], row)
                    trials[s, g, arm] = row
                    print(json.dumps(row), file=f, flush=True)
                print(s, g, "matched and cut", flush=True)
    delta = {arm: {k: [[trials[s, "A+", arm][i] - trials[s, "B+", arm][i]
                       for i in ids] for s in range(6)] for k, ids in cells.items()}
             for arm in ("intact", *cuts)}
    scores = {arm: {k: score(delta["intact"][k], delta[arm][k])
                    for k in targets} for arm in cuts}
    (out/"report.json").write_text(json.dumps(dict(scores=scores, delta=delta), indent=2))
    print(scores)


if __name__ == "__main__":
    main()
