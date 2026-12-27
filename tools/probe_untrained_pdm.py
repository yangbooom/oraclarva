"""Untrained Step 98 control for stimulus-common PDM and cast changes."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.signal import lfilter

from audit_cast_voltage import build
from indexed_signal import DEST as SOURCE, base, restore, learned, setup, read_snapshot

DEST=SOURCE.parent/"untrained_pdm98"
MODES=(("blank","A"),("square","A"),("square","B"),("triangle","A"),("triangle","B"))


def collect(exe):
    ref,ctx,labels=base.d.load_reference()
    setup(ref["fit"],ref["parameters"])
    state=learned.cond._S
    groups=dict(app=state["mbon"][state["app_local"]],av=state["mbon"][state["av_local"]],
                **learned._C["steer"])
    groups["PDM-DN"]=ctx.groups["PDM-DN"]
    sizes=np.array([len(v) for v in groups.values()])
    for seed in range(6):
        folder=base.ROOT/f"data/local/research98/seed{seed}"
        meta=base.verify(folder)
        graph=folder/"brain.olb"
        old=json.loads((SOURCE.parent/f"indexed_memory98/intact/learning_off/{seed}.json").read_text())
        if meta["seed"]!=seed or {r["graph"] for r in old["trials"]}!={base.digest(graph)}:
            raise ValueError("Untrained graph mismatch")
        net=restore(graph,ctx.network(seed),seed)
        if (net.weights!=ctx.network(seed).weights).nnz:
            raise ValueError("Changed untrained weights")
        raw=np.zeros((5,4000,len(groups)),np.int64)
        for j,(mode,odor) in enumerate(MODES):
            ids=state["odor_"+odor.lower()]
            sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
            row=read_snapshot(seed,"none","untrained",ref["parameters"],groups,net,receptors=sides,
                              odor=odor,indexed=True,square=mode=="square",blank=mode=="blank",
                              group_ms=raw[j])
            np.testing.assert_array_equal(raw[j].reshape(4,1000,-1).sum(1)/sizes,
                                          [[r[k] for k in groups] for r in row["bins_hz"]])
            np.testing.assert_array_equal(raw[j,:1000],raw[0,:1000])
        delayed=np.zeros((5,4000,3),np.uint8)
        channels=[list(groups).index(k) for k in ("left","right","PDM-DN")]
        delayed[:,1:]=raw[:,:-1,channels]
        np.testing.assert_array_equal(delayed[:,1:],raw[:,:-1,channels])
        buf=subprocess.check_output([exe,folder/"cast"],input=delayed.tobytes())
        a=np.frombuffer(buf,np.float64).reshape(5,4000,2,6)
        np.testing.assert_allclose(a[:,:,0,4],lfilter([1.],[1.,-np.exp(-.001/.5)],delayed[:,:,2],axis=1),atol=1e-12,rtol=0)
        np.testing.assert_array_equal((a[:,:,:,1]==0)&(a[:,:,:,0]>=a[:,:,:,2]),a[:,:,:,3])
        np.savez_compressed(DEST/f"{seed}.npz",keys=MODES,names=list(groups),sizes=sizes,
                            counts=raw,values=a,graph=base.digest(graph))
        print("verified",seed,flush=True)


def audit():
    trained=json.loads((SOURCE/"rows.json").read_text())
    common=json.loads((SOURCE.parent/"cast_voltage98/common.json").read_text())["summary"]
    data=[]
    for seed in range(6):
        with np.load(DEST/f"{seed}.npz") as z:
            p=z["names"].tolist().index("PDM-DN")
            hz=z["counts"][:,1000:3000,p].sum(1)/z["sizes"][p]/2
            gate=lfilter([.04],[1.,-.95],z["values"][:,:,0,4],axis=1)[:,1000:3000].mean(1)
            casts=z["values"][:,1000:3000,:,3].sum((1,2))
            data.append(np.stack([hz,gate,casts],axis=1))
    raw=np.stack(data)
    report={"blank":raw[:,0].tolist()}
    for j,(mode,odor) in enumerate(MODES[1:],1):
        delta=raw[:,j]-raw[:,0]
        ref=np.array([np.mean([r["PDM-DN"] for r in trained[mode+"_net"]
                               if r["seed"]==i and r["odor"]==odor]) for i in range(6)])
        report[mode+odor]=dict(delta=delta.tolist(),mean=delta.mean(0).tolist(),
                              negative=(delta<0).sum(0).tolist(),trained_pdm=ref.tolist(),
                              trained_gate=common[mode+odor]["seed_common_mV"],
                              passed=bool((delta[:,0]<0).sum()>=5 and delta[:,0].mean()<0))
    return report


if __name__=="__main__":
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("Set PYTHONHASHSEED=0")
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        collect(build(Path(tmp)))
    result=audit()
    (DEST/"report.json").write_text(json.dumps(result,indent=2))
    for k,v in result.items():
        if k!="blank":
            print(k,v["mean"],v["negative"],np.mean(v["trained_pdm"]))
