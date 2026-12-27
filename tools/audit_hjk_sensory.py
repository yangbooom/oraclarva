"""Verify archived matched-pose prefixes and separate common-input restoration effects."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"data/local/l1em_public_connectome/runs/control/mujoco_v1"
DEST=ROOT/"hjk_replay98"
NAMES=("left","right","mdn","forward","pdm","cast_left","cast_right")
MEASURES=(*NAMES,"cast_sum","app","av","valence")


def first(mask):
    where=np.flatnonzero(mask)
    return int(where[0]) if where.size else None


def summarize(x):
    return dict(values=x.tolist(),mean=float(x.mean()),positive=int((x>0).sum()),negative=int((x<0).sum()))


def audit():
    data={}
    timing=[]
    for seed in range(6):
        rows=json.loads((ROOT/f"hjk_movement98/{seed}.json").read_text())
        for slot in (1,2):
            for g in ("A+","B+"):
                for sign in (0,1,-1):
                    with np.load(DEST/f"{seed}-{slot}-{g}-{sign}.npz") as z:
                        assert z["names"].tolist()==list(NAMES)
                        a,b=z["original"],z["restored"]
                        limit=int(z["prefix_length"])
                        mbon=z["mbon"]
                        assert a.shape==b.shape==(20000,7) and mbon.shape==(20000,2,2)
                        assert not a[0,:5].any() and not b[0,:5].any()
                    if sign==0:
                        with np.load(ROOT/f"naive_ms98/{seed}-{slot}-{g}-A-0.npz") as z:
                            assert z["names"].tolist()==["app","av","forward","MDN","left","right","PDM-DN"]
                            sizes=z["sizes"][[4,5,3,2,6]]
                            np.testing.assert_array_equal(z["counts"][:-1,[4,5,3,2,6]],a[1:,:5])
                            np.testing.assert_array_equal(z["counts"][:,:2],mbon[:,0])
                    else:
                        old=("indexed_memory98","indexed_second98")[slot-1]
                        with np.load(ROOT/f"{old}/intact/paired/seed{seed}/{g}B_{sign}.npz") as x, np.load(
                            ROOT/f"hjk_movement98/{seed}-{slot}-{g}-{sign}.npz") as y:
                            np.testing.assert_array_equal(a[:,5:].any(1),x["trace"][:,45])
                            np.testing.assert_array_equal(b[:limit,5:].any(1),y["trace"][:limit,45])
                        r,=[r for r in rows if (r["slot"],r["group"],r["sign"])==(slot,g,sign)]
                        assert limit==(20000 if r["first_ms"] is None else r["first_ms"]+1)
                        times={k:first(a[:limit,i]!=b[:limit,i]) for i,k in enumerate(NAMES)}
                        times["mbon"]=first((mbon[:limit,0]!=mbon[:limit,1]).any(1))
                        timing.append(dict(seed=seed,slot=slot,group=g,sign=sign,xyz=r["first_ms"],**times))
                    # Contrast integer totals first to avoid rounding-induced signs.
                    net=(a-b).sum(0)
                    app,av=(mbon[:,0]-mbon[:,1]).sum(0)
                    data[seed,slot,g,sign]=np.array([*net,net[5:].sum(),app,av,3*app-4*av])
    denom=np.array([*sizes,1,1,1,16,12,48])*20
    scores={}
    for arm in ("path","uniform","net"):
        by_group={}
        for g in ("A+","B+"):
            def value(i,slot,sign):
                path=data[i,slot,g,sign]
                blank=data[i,slot,g,0]
                return {"path":path,"uniform":blank,"net":path-blank}[arm]
            by_group[g]=np.array([sum(value(i,slot,sign) for slot in (1,2) for sign in (1,-1))
                                  for i in range(6)])
        by_group["contrast"]=by_group["B+"]-by_group["A+"]
        scores[arm]={key:{name:summarize(x[:,j]/(4*denom[j])) for j,name in enumerate(MEASURES)}
                     for key,x in by_group.items()}
    return dict(timing=timing,scores=scores)


if __name__=="__main__":
    result=audit()
    (DEST/"report.json").write_text(json.dumps(result,indent=2))
    for name,v in result["scores"]["net"]["contrast"].items():
        print(name,v)
    for changed in (True,False):
        rows=[r for r in result["timing"] if (r["xyz"] is not None)==changed]
        print(changed,len(rows),[(k,sum(r[k] is not None for r in rows)) for k in (*NAMES,"mbon")])
