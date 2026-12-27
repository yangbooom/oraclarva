"""Long-run y-side persistence in saved first-slot B+/B trials."""
import json

import numpy as np

from audit_mirror_path import ROOT, crossing, event

SOURCE = ROOT/"bilateral_recovery98"


def persistence(y, sign):
    region = np.where(abs(y)>=1,sign*np.sign(y),0).astype(int)
    start, end = int(region[19999]), int(region[-1])
    leave = event(region[20000:]!=start)
    opposite = event(region[20000:]==-start) if start else None
    info = crossing(y,sign)
    duration = 120001-max(info["settle"],20001) if info["settle"] else 0
    return dict(**info,at20=start,exit_after20=20000+leave if leave else None,
                opposite_after20=20000+opposite if opposite else None,
                final_run_after20_ms=duration,high_after20_ms=int((region[20000:]==1).sum()),
                low_after20_ms=int((region[20000:]==-1).sum()),
                y20_um=float(y[19999]),y120_um=float(y[-1]))


def audit():
    rows=[]
    for seed in range(6):
        for sign in (1,-1):
            with np.load(SOURCE/f"{seed}_{sign}.npz") as file:
                a=file["trace"]
            if a.shape!=(120000,58) or not np.isfinite(a).all():
                raise ValueError("Invalid recording")
            path=ROOT/"indexed_memory98/intact/paired"/f"seed{seed}"/f"B+B_{sign}.npz"
            with np.load(path) as saved:
                np.testing.assert_array_equal(a[:20000,:46],saved["trace"])
            angle=np.degrees(np.arctan2(a[:,1]-a[:,4],a[:,3]-a[:,0]))
            turn=event(abs(angle)>=5)
            first=int(np.sign(angle[turn-1]))*sign if turn else 0
            rows.append(dict(seed=seed,sign=sign,turn=turn,first=first,
                             head=persistence(a[:,1]*1e6,sign),
                             center=persistence(a[:,1:39:3].mean(1)*1e6,sign)))
    return rows


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
