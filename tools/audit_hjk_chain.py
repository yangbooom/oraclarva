"""Join matched frozen graph restoration effects across two distinct B readouts."""
import hashlib
import json

import numpy as np
from audit_first_heading import ROOT, classify

NEURAL=ROOT/"hjk_restore98"
MOTION=ROOT/"hjk_movement98"


def audit():
    records=json.loads((NEURAL/"rows.json").read_text())
    original=json.loads((NEURAL/"report.json").read_text())
    movement=json.loads((MOTION/"report.json").read_text())["scores"]
    pairs={}
    comparisons=[]
    for r in records:
        seed,slot,g=r["seed"],r["slot"],r["group"]
        graph=ROOT/f"cross_square98/{seed}-{slot}-{g}.olb"
        if hashlib.sha256(graph.read_bytes()).hexdigest()!=r["graph"]:
            raise ValueError("Graph changed")
        root=ROOT/("indexed_memory98" if slot==1 else "indexed_second98")/"intact/paired"
        old=json.loads((root/f"{seed}.json").read_text())
        if {t["graph"] for t in old["trials"] if t["group"]==g and t["odor"]=="B"}!={r["graph"]}:
            raise ValueError("Different neural and body graphs")
        trials=json.loads((MOTION/f"{seed}.json").read_text())
        row={"changed":r["changed"]}
        for k in ("valence","PDM-DN"):
            def response(arm):
                return r[arm]["triangle"][k]-r[arm]["blank"][k]
            row[k]=response("original")-response("restored")
        row["center"]=0.
        for sign in (-1,1):
            t,=[x for x in trials if (x["slot"],x["group"],x["sign"])==(slot,g,sign)]
            if t["changed"]!=r["changed"]:
                raise ValueError("Mismatch in number of restored edges")
            with np.load(root/f"seed{seed}/{g}B_{sign}.npz") as a,np.load(MOTION/f"{seed}-{slot}-{g}-{sign}.npz") as b:
                x,y=a["trace"],b["trace"]
            h,k=classify(x,sign),classify(y,sign)
            np.testing.assert_allclose([h["y_um"],k["y_um"]],[t["original"]["center"],t["restored"]["center"]],atol=1e-10,rtol=0)
            row["center"]+=sign*(h["y_um"]-k["y_um"])
            def first(mask):
                ticks=np.flatnonzero(mask)
                return int(ticks[0]) if ticks.size else None
            xyz=first((x[:,:39]!=y[:,:39]).any(1))
            assert xyz==t["first_ms"]
            comparisons.append(dict(seed=seed,slot=slot,group=g,sign=sign,
                cast=first(x[:,45]!=y[:,45]),wave=first((x[:,39:45]!=y[:,39:45]).any(1)),xyz=xyz,
                first_changed=h["first5"]!=k["first5"],time_changed=h["ms5"]!=k["ms5"],
                original=h["center"],restored=k["center"],delta=sign*(h["y_um"]-k["y_um"])))
        pairs[seed,slot,g]=row
    if len(pairs)!=24 or len(comparisons)!=48:
        raise ValueError("Incomplete graph panel")
    summary={}
    for name in ("changed","valence","PDM-DN","center"):
        by_group={g:np.array([sum(pairs[i,s,g][name] for s in (1,2))/2 for i in range(6)]) for g in ("A+","B+")}
        delta=by_group["B+"]-by_group["A+"]
        if name!="changed":
            expected=movement["center"]["effect"] if name=="center" else original[name]["full"]["effect"]["delta"]
            np.testing.assert_allclose(delta,expected,atol=1e-10,rtol=0)
        summary[name]={k:x.tolist() for k,x in {**by_group,"contrast":delta}.items()}
    return dict(summary=summary,trials=comparisons)


if __name__=="__main__":
    result=audit()
    (MOTION/"chain.json").write_text(json.dumps(result,indent=2))
    for k,d in result["summary"].items():
        print(k,{g:round(np.mean(v),4) for g,v in d.items()},d["contrast"])
    for g in ("B+","A+"):
        t=[x for x in result["trials"] if x["group"]==g]
        print(g,[sum(r[k] is not None for r in t) for k in ("cast","wave","xyz")],
              sum(r["first_changed"] for r in t),sum(r["time_changed"] for r in t),
              [(r["seed"],r["slot"],r["sign"],r["original"],r["restored"]) for r in t if r["original"]!=r["restored"]])
        print("only wave",sum(r["wave"] is not None and r["cast"] is None for r in t))
