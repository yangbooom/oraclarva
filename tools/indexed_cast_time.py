"""Retrieval under indexed common stimuli, with time-resolved isolated cast events."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from indexed_signal import DEST as SOURCE, GRAPHS, base, restore, learned, setup, read_snapshot

DEST = SOURCE.parent/"indexed_cast_time98"


def collect(seed,exe):
    ref,ctx,labels = base.d.load_reference()
    setup(ref["fit"],ref["parameters"])
    state = learned.cond._S
    groups = dict(app=state["mbon"][state["app_local"]], av=state["mbon"][state["av_local"]],
                  kc=state["kc"],MDN=ctx.groups["MDN"],forward=ctx.groups["dVNC_to_A8_A9"],
                  **learned._C["steer"])
    groups["PDM-DN"] = ctx.groups["PDM-DN"]
    sizes = np.array([len(v) for v in groups.values()])
    old = json.loads((SOURCE/"rows.json").read_text())
    keys,raw = [],[]
    for slot in (1,2):
        for g in ("A+","B+"):
            graph=GRAPHS/f"{seed}-{slot}-{g}.olb"
            net=restore(graph,ctx.network(seed),seed)
            for mode in ("blank","square","triangle"):
                for odor in ("A" if mode=="blank" else "AB"):
                    expected,=[r for r in old[mode] if (r["seed"],r["slot"],r["group"],r["odor"])==(seed,slot,g,odor)]
                    counts=np.zeros((4000,len(groups)),np.int64)
                    ids=state["odor_"+odor.lower()]
                    sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                    row=read_snapshot(seed,g,"paired",ref["parameters"],groups,net,receptors=sides,
                                      odor=odor,indexed=True,square=mode=="square",blank=mode=="blank",
                                      group_ms=counts)
                    if row["bins_hz"]!=expected["bins_hz"]:
                        raise ValueError("Original bins differ")
                    np.testing.assert_array_equal(counts.reshape(4,1000,-1).sum(1)/sizes,
                                                  [[b[k] for k in groups] for b in expected["bins_hz"]])
                    keys.append((str(slot),g,mode,odor))
                    raw.append(counts)
    raw=np.stack(raw)
    indices=[list(groups).index(k) for k in ("left","right","PDM-DN")]
    if raw.min()<0 or raw.max()>255:
        raise ValueError("Count out of range")
    delayed=np.zeros((len(keys),4000,3),np.uint8)
    delayed[:,1:]=raw[:,:-1,indices]
    folder=base.ROOT/f"data/local/research98/seed{seed}"
    if base.verify(folder)["seed"]!=seed:
        raise ValueError("Wrong seed")
    output=subprocess.check_output([exe,folder/"cast"],input=delayed.tobytes())
    events=np.frombuffer(output,np.uint8).reshape(len(keys),4000,4)
    with np.load(SOURCE.parent/"naive_cast98"/f"{seed}.npz") as z:
        old_keys=z["keys"].tolist()
        for i,(slot,g,mode,odor) in enumerate(keys):
            if mode=="blank":
                j=old_keys.index([slot,g,"A","0"])
                np.testing.assert_array_equal(events[i],z["events"][j,:4000])
            else:
                b=keys.index((slot,g,"blank","A"))
                np.testing.assert_array_equal(raw[i,:1000],raw[b,:1000])
                np.testing.assert_array_equal(events[i,:1000],events[b,:1000])
    np.savez_compressed(DEST/f"{seed}.npz",keys=keys,counts=raw,names=list(groups),sizes=sizes,events=events)
    print("verified",seed,flush=True)


def main():
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("Set PYTHONHASHSEED=0")
    if len(sys.argv)==3:
        collect(int(sys.argv[1]),sys.argv[2])
        return
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        native=base.ROOT/"native"
        source=(native/"naive_cast.cpp").read_text().replace("20000","4000")
        (root/"probe.cpp").write_text(source)
        exe=root/"cast"
        subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off","-I",native,
                        native/"lif_core.cpp",native/"mobile_cast.cpp",root/"probe.cpp","-o",exe],check=True)
        def worker(i):
            subprocess.run([sys.executable,__file__,str(i),exe],check=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(worker,range(6)))


if __name__=="__main__":
    main()
