"""Offline comparison: fixed PDM and cast, differing contralateral relay inhibition."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/offset_pdm_swap98"


def audit():
    rows=[]
    for seed in range(6):
        folder=ROOT/f"data/local/research98/seed{seed}"
        config=(folder/"cast").read_text().split()
        if (float(config[7]),float(config[8]),float(config[15]))!=(0.,4e-10,0.):
            raise ValueError("Unexpected steering coefficients")
        links=[line.split()[1:] for line in (folder/"cast.steer").read_text().splitlines()
               if line.startswith("synapse ")]
        for side in (0,1):
            for src,dst,value,kind in ((8+side,side,4e-9,"excitatory"),
                                       (8+side,1-side,2e-9,"inhibitory"),
                                       (side,side+2,2.4e-9,"excitatory")):
                if [str(src),str(dst),str(value),kind,"0"] not in links:
                    raise ValueError("Unexpected relay connectivity")
        with np.load(SOURCE/f"{seed}.npz") as z:
            u=z["inputs"].astype(int)
            e=z["events"].astype(int)
        np.testing.assert_array_equal(u[1,...,:2],u[0,...,:2])
        np.testing.assert_array_equal(u[1,...,2],u[0,:,:,::-1,:,2])
        np.testing.assert_array_equal(e[1,...,:2],e[0,:,:,::-1,:,:2])
        for order_idx,order in enumerate(("AB","BA")):
            for mode_idx,mode in enumerate(("triangle","blank")):
                for receiver,group in enumerate(("B+","A+")):
                    a=(1,order_idx,mode_idx,receiver)
                    b=(0,order_idx,mode_idx,1-receiver)
                    steering=np.flatnonzero((u[a][:,:2]!=u[b][:,:2]).any(1))
                    cast=np.flatnonzero(e[a][:,:2].any(1))
                    va,vb=e[a][:,2],e[b][:,2]
                    diff=np.flatnonzero(va!=vb)
                    # A steering impulse can affect a relay at t, an A1 premotor
                    # spike at t+1 and direct output at t+2 at the earliest.
                    if diff.size:
                        assert steering.size and steering[0]+2<=diff[0]
                        assert cast.size and cast[0]+3<=diff[0]
                    prior=[int(t-steering[np.searchsorted(steering,t-2,side="right")-1]) for t in diff]
                    elapsed=[int(t-cast[np.searchsorted(cast,t-3,side="right")-1]) for t in diff]
                    delta=int(va.sum()-vb.sum())
                    rows.append(dict(seed=seed,order=order,mode=mode,receiver=group,
                                     steering_diff_ms=int(steering.size),cast_ticks=cast.tolist(),
                                     swapped=int(va.sum()),donor=int(vb.sum()),delta=delta,
                                     mismatches=diff.tolist(),lags_steering=prior,lags_cast=elapsed,
                                     unmatched_count=abs(delta),balanced_disagreements=int(diff.size)-abs(delta)))
    result={}
    for mode in ("triangle","blank"):
        block=[r for r in rows if r["mode"]==mode]
        affected=[r for r in block if r["mismatches"]]
        result[mode]=dict(steering_diff=sum(r["steering_diff_ms"]>0 for r in block),
                          cast_present=sum(bool(r["cast_ticks"]) for r in block),
                          different=len(affected),same_count=sum(r["delta"]==0 for r in affected),
                          changed_count=sum(r["delta"]!=0 for r in affected),
                          total_disagreement=sum(len(r["mismatches"]) for r in block),
                          unmatched_count=sum(r["unmatched_count"] for r in block),
                          balanced_disagreements=sum(r["balanced_disagreements"] for r in block),
                          lags_cast=np.percentile([v for r in block for v in r["lags_cast"]],[0,50,100]).tolist(),
                          lags_steering=np.percentile([v for r in block for v in r["lags_steering"]],[0,50,100]).tolist())
    return dict(summary=result,rows=rows)


if __name__=="__main__":
    result=audit()
    (SOURCE/"relay.json").write_text(json.dumps(result,indent=2))
    print(result["summary"])
