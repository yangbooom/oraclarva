"""Extend the standard B triangle through 10 seconds of post-offset observation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from indexed_cast_time import DEST as SOURCE, GRAPHS, base, restore, learned, setup, read_snapshot

DEST=SOURCE.parent/"long_offset98"


def main():
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("Set PYTHONHASHSEED=0")
    DEST.mkdir(exist_ok=True)
    ref,ctx,labels=base.d.load_reference()
    setup(ref["fit"],ref["parameters"])
    state=learned.cond._S
    groups=dict(app=state["mbon"][state["app_local"]],av=state["mbon"][state["av_local"]],
                kc=state["kc"],MDN=ctx.groups["MDN"],forward=ctx.groups["dVNC_to_A8_A9"],
                **learned._C["steer"])
    groups["PDM-DN"]=ctx.groups["PDM-DN"]
    ids=state["odor_b"]
    sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
    with tempfile.TemporaryDirectory() as tmp:
        native=base.ROOT/"native"
        exe=Path(tmp)/"cast"
        subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off",native/"lif_core.cpp",
                        native/"mobile_cast.cpp",native/"naive_cast.cpp","-o",exe],check=True)
        for seed in range(6):
            folder=base.ROOT/f"data/local/research98/seed{seed}"
            if base.verify(folder)["seed"]!=seed:
                raise ValueError("Wrong seed")
            with np.load(SOURCE/f"{seed}.npz") as z:
                keys=z["keys"].tolist()
                old=z["counts"]
                events=z["events"]
                names=z["names"].tolist()
                assert names==list(groups)
            for slot in (1,2):
                for group in ("A+","B+"):
                    graph=GRAPHS/f"{seed}-{slot}-{group}.olb"
                    net=restore(graph,ctx.network(seed),seed)
                    counts=np.zeros((13000,len(groups)),np.int64)
                    read_snapshot(seed,group,"paired",ref["parameters"],groups,net,
                                  receptors=sides,odor="B",indexed=True,group_ms=counts,duration_ms=13000)
                    j=keys.index([str(slot),group,"triangle","B"])
                    np.testing.assert_array_equal(counts[:4000],old[j])
                    # The fixed-size isolated cast driver consumes 20 s. Its causal
                    # first 13 s are retained. No padded sample enters the analysis.
                    delayed=np.zeros((20000,3),np.uint8)
                    cols=[names.index(k) for k in ("left","right","PDM-DN")]
                    delayed[1:13000]=counts[:-1,cols]
                    np.testing.assert_array_equal(delayed[1:13000],counts[:-1,cols])
                    buf=subprocess.check_output([exe,folder/"cast"],input=delayed.tobytes())
                    cast=np.frombuffer(buf,np.uint8).reshape(20000,4)[:13000]
                    np.testing.assert_array_equal(cast[:4000],events[j])
                    b=keys.index([str(slot),group,"blank","A"])
                    with np.load(SOURCE.parent/f"naive_ms98/{seed}-{slot}-{group}-A-0.npz") as z:
                        cols=[names.index(k) for k in z["names"].tolist()]
                        blank=z["counts"][:13000]
                        np.testing.assert_array_equal(blank[:4000],old[b][:,cols])
                        pdm=blank[:,z["names"].tolist().index("PDM-DN")]
                    with np.load(SOURCE.parent/f"naive_cast98/{seed}.npz") as z:
                        idx=z["keys"].tolist().index([str(slot),group,"A","0"])
                        blank_cast=z["events"][idx,:13000]
                        np.testing.assert_array_equal(blank_cast[:4000],events[b])
                    np.savez_compressed(DEST/f"{seed}-{slot}-{group}.npz",counts=counts,names=names,
                                        events=cast,blank_cast=blank_cast,blank_pdm=pdm)
            print("verified",seed,flush=True)


if __name__=="__main__":
    main()
