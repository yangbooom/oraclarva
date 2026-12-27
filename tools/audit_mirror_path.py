"""Offline mirrored-field divergence and y=0 recrossing from 96 frozen trials."""
import json
from statistics import median

import numpy as np

from audit_first_heading import ROOT, classify


def event(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0])+1 if idx.size else None


def crossing(y, sign):
    region = np.where(abs(y)>=1, np.sign(y), 0).astype(int)
    depart = event(region!=0)
    side = int(region[depart-1]) if depart else 0
    ret = event((np.arange(len(y))>=depart) & (region!=side)) if depart else None
    opposite = event(region==-side) if depart else None
    final = int(region[-1])
    outside = np.flatnonzero(region!=final)
    settle = (int(outside[-1])+2 if outside.size else 1) if final else None
    return dict(depart=depart,initial=side*sign,returned=ret,opposite=opposite,
                final=final*sign,settle=settle,held=bool(settle and len(y)+1-settle>=1000))


def stats(rows, key):
    ts = [r[key] for r in rows if r[key] is not None]
    return [len(ts),median(ts) if ts else None]


def audit():
    folder = ROOT/"indexed_second98"
    records = json.loads((folder/"heading.json").read_text())["rows"]
    pairs, trials = [], []
    source = {}
    for row in records:
        seed,slot,odor,sign = [row[k] for k in ("seed","slot","odor","sign")]
        group = (odor if row["rewarded"] else ("A" if odor=="B" else "B"))+"+"
        directory = ROOT/("indexed_memory98" if slot==1 else "indexed_second98")
        with np.load(directory/f"intact/paired/seed{seed}/{group}{odor}_{sign}.npz") as z:
            trace = z["trace"]
        if any(row[k]!=v for k,v in classify(trace,sign).items()):
            raise ValueError("Heading record mismatch")
        xyz = trace[:,:39].reshape(-1,13,3)
        center = xyz[:,:,1].mean(1)*1e6
        trial = dict(seed=seed,slot=slot,group=group,odor=odor,sign=sign,order=row["order"],
                     rewarded=row["rewarded"],turn=row["ms5"],first=row["first5"],
                     head=crossing(xyz[:,0,1]*1e6,sign),center=crossing(center,sign))
        trials.append(trial)
        key = seed,slot,group,odor
        if key not in source:
            source[key] = xyz,center,trial,trace[:,39:]
            continue
        a,y,other,timing=source.pop(key)
        if sign!=-other["sign"]:
            raise ValueError("Missing opposite gradient")
        turn=trial["turn"]
        pairs.append(dict(seed=seed,slot=slot,group=group,odor=odor,order=row["order"],
                          rewarded=row["rewarded"],turn=turn,other_turn=other["turn"],
                          xyz=event(np.any(a!=xyz,axis=(1,2))),
                          micron=event(np.any(np.linalg.norm(a-xyz,axis=2)>=1e-6,axis=1)),
                          center=event(abs(center-y)>=1),
                          wave=event(np.any(timing[:,:6]!=trace[:,39:45],axis=1)),
                          cast=event(timing[:,6]!=trace[:,45])))
    if source or len(pairs)!=48:
        raise ValueError("Incomplete pairs")
    summary = {}
    for odor in ("all","A","B"):
        selected=[r for r in pairs if odor in ("all",r["odor"])]
        summary[odor]={k:stats(selected,k) for k in ("turn","xyz","micron","center","wave","cast")}
        for name in ("head","center"):
            points = [r[name] for r in trials if odor in ("all",r["odor"])]
            out = {k:stats(points,k) for k in ("depart","returned","opposite","settle")}
            out["held"]=sum(r["held"] for r in points)
            out["transition"]={f"{i}_{j}":sum(r["initial"]==i and r["final"]==j for r in points)
                               for i in (-1,0,1) for j in (-1,0,1)}
            summary[odor][name+"_crossing"]=out
    return dict(summary=summary,pairs=pairs,trials=trials)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
