"""Single-worker 150 Hz readout of hash-matched 10 s crossed-order training."""
import json
import os
from statistics import mean

import numpy as np

from cross_indexed_order import FIRST, DEST as SECOND, base
from probe_memory_transfer import read_snapshot
from run_track_b import learned, setup

DEST = FIRST.parent / "cross_square98"


def summarize(rows, names):
    data = {(r["seed"],r["slot"],r["group"],r["odor"]):r for r in rows}
    if len(data) != 48 or len(rows) != 48:
        raise ValueError("Incomplete crossed panel")
    output = {}
    for name in names:
        result = {}
        for odor, sign in (("A",1), ("B",-1)):
            for order, slot in (("AB",1), ("BA",2)):
                result[order+odor] = [sign*(data[i,slot,"A+",odor][name] -
                                            data[i,3-slot,"B+",odor][name]) for i in range(6)]
            result[odor] = [(a+b)/2 for a,b in zip(result["AB"+odor], result["BA"+odor], strict=True)]
        result["combined"] = [(a+b)/2 for a,b in zip(result["A"],result["B"], strict=True)]
        output[name] = {}
        for key, values in result.items():
            row = dict(delta=values, mean=mean(values), positive=sum(x>0 for x in values),
                       negative=sum(x<0 for x in values))
            if name in ("valence","PDM-DN"):
                direction = 1 if name == "valence" else -1
                row["passed"] = sum(direction*x>0 for x in values)>=5 and direction*mean(values)>0
            output[name][key] = row
    return output


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0")
    ref, ctx, labels = base.d.load_reference()
    setup(ref["fit"], ref["parameters"])
    state = learned.cond._S
    groups = dict(app=state["mbon"][state["app_local"]], av=state["mbon"][state["av_local"]],
                  kc=state["kc"], MDN=ctx.groups["MDN"], forward=ctx.groups["dVNC_to_A8_A9"],
                  **learned._C["steer"])
    groups["PDM-DN"] = ctx.groups["PDM-DN"]
    DEST.mkdir(exist_ok=True)
    networks = {}
    for i in range(6):
        net = ctx.network(i)
        for slot, root in enumerate((FIRST,SECOND),1):
            saved = json.loads((root/"intact"/"paired"/f"{i}.json").read_text())
            if (saved["seed"],saved["condition"],saved["arm"],saved.get("reward_slot",1),
                saved["step98"]) != (i,"paired","intact",slot,base.digest(base.d.STEP)):
                raise ValueError("Unexpected reference")
            for group in ("A+","B+"):
                path = DEST/f"{i}-{slot}-{group}.olb"
                trained, changed = base.d.train_memory(net,ctx,state,i,group,"paired",second=slot==2)
                base.export_graph(path,trained,ctx.background_hz,ctx.background_mv,i)
                digest = base.digest(path)
                trials = [t for t in saved["trials"] if t["group"] == group]
                if len(trials)!=4 or {t["graph"] for t in trials}!={digest} or changed!=saved["changed_weights"][group]:
                    raise ValueError(f"Graph mismatch {path}")
                networks[i,slot,group] = trained, digest
                print("verified",i,slot,group,changed,flush=True)
    rows = []
    with (DEST/"probes.jsonl").open("w") as stream:
        for (seed,slot,group),(trained,digest) in networks.items():
            for odor in "AB":
                ids = state["odor_"+odor.lower()]
                sides = tuple(np.sort(ids[(labels[ids]%4)==b]) for b in (1,2))
                if any(len(x)!=3 for x in sides):
                    raise ValueError("Expected six ORNs")
                row = read_snapshot(seed,group,"paired",ref["parameters"],groups,trained,
                                    square=True,odor=odor,receptors=sides)
                row.update(slot=slot,odor=odor,graph=digest)
                rows.append(row)
                print(json.dumps(row),file=stream,flush=True)
            print("read", seed,slot,group,flush=True)
    (DEST/"report.json").write_text(json.dumps(summarize(rows,[*groups,"valence"]),indent=2))


if __name__ == "__main__":
    main()
