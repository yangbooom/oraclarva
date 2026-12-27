"""Motor events and first physical divergence with matched stimulus draws."""
import json
import numpy as np
from touch_phase import REF, DEST
from touch_sham import DEST as SHAM


def first(mask):
    indices=np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def compare(a,b,t):
    if a.shape!=b.shape or a.shape!=(40000,46) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('invalid pair')
    np.testing.assert_array_equal(a[:t],b[:t])
    delta=a[t:t+10000]-b[t:t+10000]
    xy=delta[:,:39].reshape(-1,13,3)[:,:,:2]
    dist=np.linalg.norm(xy,axis=2)*1e6
    return dict(cast=first(delta[:,45]!=0),forward=first((delta[:,39:45]!=0).any(1)),
                motion=first((dist>=1).any(1)),peak=float(dist.max()))


if __name__=='__main__':
    rows=[]
    for s in range(6):
        for t,p,q in [(12000,REF/f'{s}_original.npz',SHAM/f'{s}.npz'),
                      (14500,DEST/f'{s}.npz',DEST/f'late_{s}.npz')]:
            with np.load(p) as x,np.load(q) as y:
                r=compare(x['trace'],y['trace'],t)
            rows.append(dict(seed=s,onset=t,**r))
            print(s,t,r['cast'],r['forward'],r['motion'],round(r['peak'],2))
    (DEST/'divergence.json').write_text(json.dumps(rows,indent=2))
