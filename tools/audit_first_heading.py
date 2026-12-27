"""Physical first heading, terminal heading and centroid displacement in 96 saved trials."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data/local/l1em_public_connectome/runs/control/mujoco_v1"
METRICS = ("first1","first5","first10","last5","center")


def classify(trace, sign, *, short_probe=False):
    if trace.shape != (3000 if short_probe else 20000,46) or not np.isfinite(trace).all() or sign not in (-1,1):
        raise ValueError("Invalid trace")
    dx = trace[:,3]-trace[:,0]
    dy = trace[:,1]-trace[:,4]
    if np.min(np.hypot(dx,dy))<1e-12:
        raise ValueError("Degenerate heading")
    angle = np.degrees(np.arctan2(dy,dx))
    y = sum(map(float, trace[-1,1:39:3]))/13*1e6
    row = dict(y_um=y, center=sign*int(np.sign(y)) if abs(y)>=1 else 0,
               last_deg=float(angle[-1]), last5=sign*int(np.sign(dy[-1])) if abs(angle[-1])>=5 else 0)
    casts = np.flatnonzero(trace[:,45])
    row["cast_tick"] = int(casts[0]) if casts.size else None
    for threshold in (1,5,10):
        idx = np.flatnonzero(abs(angle)>=threshold)
        row[f"first{threshold}"] = sign*int(np.sign(dy[idx[0]])) if idx.size else 0
        row[f"ms{threshold}"] = int(idx[0])+1 if idx.size else None
    return row


def counts(values):
    return [values.count(k) for k in (1,-1,0)]


def report():
    table = {}
    for slot,folder in enumerate(("indexed_memory98","indexed_second98"),1):
        root = ROOT/folder/"intact/paired"
        for seed in range(6):
            source = json.loads((root/f"{seed}.json").read_text())
            if (source["seed"],source["arm"],source["condition"],source.get("reward_slot",1)) != (seed,"intact","paired",slot):
                raise ValueError("Wrong panel")
            for trial in source["trials"]:
                group,odor,sign = (trial[k] for k in ("group","odor","sign"))
                order = "AB" if (slot==1)==(group=="A+") else "BA"
                with np.load(root/f"seed{seed}"/f"{group}{odor}_{sign}.npz") as data:
                    row = classify(data["trace"],sign)
                if row["y_um"]!=trial["displacement_y_um"]:
                    raise ValueError("Wrong endpoint")
                rewarded = group[0]==odor
                key = (seed,order,sign,odor,rewarded)
                if key in table:
                    raise ValueError("Duplicate key")
                table[key] = dict(seed=seed,order=order,sign=sign,odor=odor,rewarded=rewarded,slot=slot,**row)
    if len(table)!=96:
        raise ValueError("Incomplete panel")
    rows = list(table.values())
    summaries = {}
    for order in ("AB","BA","all"):
        for sign in (1,-1,0):
            for odor in ("A","B","all"):
                subset = [x for x in rows if order in ("all",x["order"]) and sign in (0,x["sign"])
                          and odor in ("all",x["odor"])]
                stats = {}
                for name in METRICS:
                    paired = [x for x in subset if x["rewarded"]]
                    diffs = [(x["seed"],x[name]-table[x["seed"],x["order"],x["sign"],x["odor"],False][name])
                             for x in paired]
                    stats[name] = dict(reward=counts([x[name] for x in paired]),
                                       other=counts([x[name] for x in subset if not x["rewarded"]]),
                                       pair_sign=counts([int(np.sign(d)) for _,d in diffs]),
                                       balanced=[mean(d for i,d in diffs if i==seed) for seed in range(6)])
                for name in ("last5","center"):
                    stats["first_to_"+name] = counts([x["first5"]*x[name] for x in subset if x["first5"]])
                summaries[f"{order}_{sign}_{odor}"] = stats
    # Negate the product to compare physical y directions across mirrored fields.
    mirrored = {name:counts([-r[name]*table[r["seed"],r["order"],-1,r["odor"],r["rewarded"]][name]
                             for r in rows if r["sign"]==1]) for name in METRICS}
    return dict(rows=rows,summary=summaries,physical_same_opposite_neutral=mirrored,
                stable_thresholds=sum(r["first1"]==r["first5"]==r["first10"] for r in rows))


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
