"""Drive matched original/restored native brains with the same original path."""
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from audit_movement_exposure import concentrations
from hjk_movement import DEST as MOVEMENT, ix, prepare

DEST=MOVEMENT.parent/"hjk_replay98"
NAMES=("left","right","mdn","forward","pdm","cast_left","cast_right")


def run(exe,folder,seed,job):
    root,slot,g,n,t,target=job
    sign=t["sign"]
    ref=json.loads((MOVEMENT/f"{seed}.json").read_text())
    m,=[r for r in ref if (r["slot"],r["group"],r["sign"])==(slot,g,sign or 1)]
    if ix.base.digest(target)!=m["graph"] or m["changed"]!=n:
        raise ValueError("Restored graph mismatch")
    orig=ix.GRAPHS/f"{seed}-{slot}-{g}.olb"
    if sign:
        with np.load(root/f"intact/paired/seed{seed}/{g}B_{sign}.npz") as z:
            trace=z["trace"]
        with np.load(MOVEMENT/f"{seed}-{slot}-{g}-{sign}.npz") as z:
            restored=z["trace"]
        width=float((folder/"body.params").read_text().split()[21])/1000
        c=concentrations(trace,sign,width)
        limit=20000 if m["first_ms"] is None else m["first_ms"]+1
        np.testing.assert_array_equal(trace[:limit-1,:39],restored[:limit-1,:39])
    else:
        c=np.full((20000,2),.5)
        limit=20000
    buf=subprocess.check_output([exe,folder,orig,target],input=c.tobytes())
    out=np.frombuffer(buf,np.int64).reshape(20000,2,9)
    if out.min()<0 or out[:, :, 5:7].max()>1:
        raise ValueError("Invalid events")
    if sign:
        np.testing.assert_array_equal(out[:,0,5:7].any(1),trace[:,45])
        np.testing.assert_array_equal(out[:limit,1,5:7].any(1),restored[:limit,45])
    path=DEST/f"{seed}-{slot}-{g}-{sign}.npz"
    with tempfile.NamedTemporaryFile(dir=DEST,delete=False) as stream:
        np.savez_compressed(stream,original=out[:,0,:7],restored=out[:,1,:7],names=NAMES,
                            mbon=out[:,:,7:],concentration=c,prefix_length=limit)
    Path(stream.name).replace(path)
    print(path.name,limit,flush=True)


def main():
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("Set PYTHONHASHSEED=0")
    DEST.mkdir(exist_ok=True)
    native=ix.base.ROOT/"native"
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        exe=root/"replay"
        subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off","-DORACLARVA_PROBE_COUNTER",
                        "-DORACLARVA_PROBE_THIN",*(native/f"{k}.cpp" for k in
                        ("lif_core","mobile_brain","mobile_plasticity","mobile_cast","hjk_sensory_replay")),
                        "-o",exe],check=True)
        with ThreadPoolExecutor(3) as pool:
            pending=[]
            for seed in range(6):
                folder=root/f"seed{seed}"
                folder.mkdir()
                jobs=list(prepare(folder,seed))
                state=ix.learned.cond._S
                with (folder/"mbon.txt").open("w") as f:
                    for key in ("app_local","av_local"):
                        ids=state["mbon"][state[key]]
                        print(len(ids),*ids,file=f)
                for job in jobs:
                    pending.append(pool.submit(run,exe,folder,seed,job))
                for source,slot,g,n,t,target in jobs:
                    if t["sign"]==1:
                        blank=source,slot,g,n,dict(t,sign=0),target
                        pending.append(pool.submit(run,exe,folder,seed,blank))
            for item in pending:
                item.result()


if __name__=="__main__":
    main()
