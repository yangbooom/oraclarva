"""Isolate APL→KC output during matched frozen memory probes."""
from dataclasses import replace
import hashlib
import json
import os
from statistics import mean
import numpy as np

from probe_kc_overlap import ROOT, learned, research_baseline, setup, overlap, selectivity
from probe_memory_transfer import read_snapshot
from probe_pdm_slope import score, summarize


def cut(weights, apl, kc):
    result = weights.copy()
    for i in apl:
        a,b = result.indptr[i:i+2]
        mask = np.isin(result.indices[a:b],kc)
        values = result.data[a:b]
        if not np.any(mask) or np.any(values[mask]>=0):
            raise ValueError("Expected inhibitory APL projection")
        values[mask] = 0
    result.eliminate_zeros()
    return result


def analyze(rows):
    output = {}
    for kind in ("square","triangle"):
        arms = {}
        for removed in (False,True):
            rr = [r for r in rows if r["kind"]==kind and r["cut"]==removed]
            q, active = [], []
            for seed in range(6):
                cells = [r for r in rr if r["seed"]==seed]
                q.append(selectivity({(r["group"],r["odor"]):r["q"] for r in cells}))
                active.append(mean(r["active"] for r in cells))
            arms[removed] = dict(q=q, active=active, apl=mean(r["apl"] for r in rr),
                                 pdm=score(rr)["combined"] if kind=="triangle" else None)
        def change(key, direction):
            return summarize([x-y for x,y in zip(arms[True][key],arms[False][key],strict=True)],direction)
        output[kind] = dict(arms=arms, q=change("q",-1),active=change("active",1))
    return output


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"],ref["parameters"])
    ctx, state = learned._C["ctx"],learned.cond._S
    base = ctx.state["base"]
    apl = base.ids([n["skid"] for n in json.loads(ctx.fit.COMPILED.read_text())["neurons"]
                    if n["name"] in ("MBE12 left","MBE12 right")])
    if len(apl)!=2:
        raise ValueError("Missing APL")
    sides = json.loads((ROOT/"pdm_slope98/report.json").read_text())["receptors"]
    hashes = {(r["seed"],r["group"]):r["matrix_sha256"] for r in map(json.loads,
              (ROOT/"reward_order_response98/probes.jsonl").read_text().splitlines())}
    prior = {(r["seed"],r["group"],r["odor"],r["kind"]):r["spikes"] for r in map(json.loads,
             (ROOT/"kc_overlap98/trials.jsonl").read_text().splitlines())}
    dest = ROOT/"apl98"
    dest.mkdir(exist_ok=False)
    rows = []
    for removed in (False,True):
        for (seed,group), sha in hashes.items():
            path = ROOT/"reward_order98"/f"{seed}-{group}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                raise ValueError("Wrong training snapshot")
            p = learned.cond.Plasticity(state["kc"],state["mbon"],state["dan"],state["modulation"],learn=False)
            stripped = p.attach(ctx.network(seed))
            with np.load(path) as data:
                np.testing.assert_array_equal(p.km_initial,data["naive"])
                p.km[:] = data["trained"]
            net = p.bake(stripped)
            if removed:
                net = replace(net,weights=cut(net.weights,apl,state["kc"]))
            av = state["av_local"]
            groups = dict(app=state["mbon"][state["app_local"]],av=state["mbon"][av],apl=apl)
            groups["PDM-DN"] = ctx.groups["PDM-DN"]
            for odor in "AB":
                ids = tuple(np.asarray(x,dtype=np.int64) for x in sides[odor])
                for kind in ("square","triangle"):
                    counts = np.zeros(len(state["kc"]),dtype=np.int64)
                    row = read_snapshot(seed,group,"paired",ref["parameters"],groups,net,
                                        square=kind=="square",odor=odor,receptors=ids,kc_counts=counts)
                    if not removed:
                        np.testing.assert_array_equal(counts,prior[seed,group,odor,kind])
                    loss = overlap(p.km_initial[:,av],p.km[:,av],counts)
                    rows.append(dict(row,kind=kind,cut=removed,odor=odor,active=int(np.count_nonzero(counts)),
                                     q=loss["q"],counts=counts.tolist()))
        (dest/"rows.json").write_text(json.dumps(rows))
    result = analyze(rows)
    (dest/"report.json").write_text(json.dumps(result,indent=2))
    print(result["triangle"])


if __name__ == "__main__":
    main()
