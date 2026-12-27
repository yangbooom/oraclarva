"""Pair fixed windows anchored to SEZ events in the intact axial branch."""
import json
import numpy as np
from pdm_routes import DEST


def windows(events, width=5000):
    start=width
    selected=[]
    for t in np.flatnonzero(events):
        if t>=start and t+width<=len(events):
            selected.append(int(t))
            start=t+width
    return selected


def project(x):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    axis=xy[:-1,6]-xy[:-1,12]
    norm=np.linalg.norm(axis,axis=1)
    if not np.all(norm>0):
        raise ValueError('degenerate posterior axis')
    step=np.diff(xy[:,4:11].mean(1),axis=0)
    return np.r_[0.,1e6*(axis*step).sum(axis=1)/norm]


def paired(on,off):
    starts=windows(on[:,53])
    if not starts:
        raise ValueError('no matched windows')
    if off[:,53].any():
        raise ValueError('residual SEZ spikes')
    def features(x):
        d=project(x)
        return np.array([[x[t:t+5000,43].sum(),d[t:t+5000].sum(),
                          x[t:t+5000,53].sum()] for t in starts])
    a,b=features(on),features(off)
    return dict(starts=starts,on=a.tolist(),off=b.tolist(),delta=(a-b).mean(0).tolist())


if __name__=='__main__':
    results={}
    for g in (0,1):
        rows=[]
        for s in range(6):
            with np.load(DEST/f'{s}_{g}1.npz') as a,np.load(DEST/f'{s}_{g}0.npz') as b:
                rows.append(paired(a['x'],b['x']))
        delta=np.array([r['delta'] for r in rows])
        print(g,sum(len(r['starts']) for r in rows),delta.round(2),delta.mean(0))
        results[g]=rows
    (DEST/'motion.json').write_text(json.dumps(results,indent=2))
