"""Indexed crossed retrieval with identified steering-cell spike times."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys

import numpy as np

from indexed_cast_time import DEST as SOURCE, GRAPHS, base, restore, learned, setup, read_snapshot

DEST=SOURCE.parent/"indexed_steering98"
TARGETS=("16851577","16950443","17736654","16520950")


def collect(seed):
    ref,ctx,labels=base.d.load_reference()
    setup(ref["fit"],ref["parameters"])
    state=learned.cond._S
    groups=dict(app=state["mbon"][state["app_local"]],av=state["mbon"][state["av_local"]],
                kc=state["kc"],MDN=ctx.groups["MDN"],forward=ctx.groups["dVNC_to_A8_A9"],
                **learned._C["steer"])
    groups["PDM-DN"]=ctx.groups["PDM-DN"]
    net=ctx.network(seed)
    ids=np.concatenate([groups["left"],groups["right"]])
    skids=[str(net.skids[i]) for i in ids]
    if len(set(skids))!=92 or not set(TARGETS)<=set(skids):
        raise ValueError("Unknown steering cells")
    with np.load(SOURCE/f"{seed}.npz") as z:
        keys=z["keys"].tolist()
        expected=z["counts"]
        names=z["names"].tolist()
    if names!=list(groups):
        raise ValueError("Group order mismatch")
    groups.update({k:np.array([i]) for k,i in zip(skids,ids)})
    counts=np.empty((len(keys),4000,len(groups)),dtype=np.int64)
    graphs={}
    for j,(slot,g,mode,odor) in enumerate(keys):
        if (slot,g) not in graphs:
            path=GRAPHS/f"{seed}-{slot}-{g}.olb"
            root="indexed_memory98" if slot=="1" else "indexed_second98"
            meta=json.loads((SOURCE.parent/root/f"intact/paired/{seed}.json").read_text())
            if {t["graph"] for t in meta["trials"] if t["group"]==g}!={base.digest(path)}:
                raise ValueError("Training graph mismatch")
            graphs[slot,g]=restore(path,net,seed)
        receptors=state["odor_"+odor.lower()]
        sides=tuple(np.sort(receptors[labels[receptors]%4==b]) for b in (1,2))
        read_snapshot(seed,g,"paired",ref["parameters"],groups,graphs[slot,g],odor=odor,
                      receptors=sides,indexed=True,blank=mode=="blank",square=mode=="square",group_ms=counts[j])
        np.testing.assert_array_equal(counts[j,:,:len(names)],expected[j])
    cells=counts[:,:,len(names):]
    for i,side in enumerate(("left","right")):
        np.testing.assert_array_equal(cells[:,:,i*46:(i+1)*46].sum(-1),expected[:,:,names.index(side)])
    if cells.min()<0 or cells.max()>255:
        raise ValueError("Invalid cell counts")
    np.savez_compressed(DEST/f"{seed}.npz",keys=keys,skids=skids,counts=cells.astype(np.uint8))
    print("verified",seed,[skids.index(k) for k in TARGETS],flush=True)


if __name__=="__main__":
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("Set PYTHONHASHSEED=0")
    if len(sys.argv)==2:
        collect(int(sys.argv[1]))
    else:
        DEST.mkdir(exist_ok=True)
        def run(i):
            subprocess.run([sys.executable,__file__,str(i)],check=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run,range(6)))
