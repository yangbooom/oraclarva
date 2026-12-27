"""Compare saved no-stimulus poses with matched +1 ms touch windows."""
import json
import numpy as np
from touch_phase import DEST, REF


def compare(x,free,t):
    if t%10 or len(x)<=t+10000 or len(free)<=(t+10000)//10:
        raise ValueError('unaligned or incomplete window')
    poses = x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    np.testing.assert_allclose(poses[:t:10],free[:t//10],atol=1e-7,rtol=6e-8)
    axis = poses[t-1,0]-poses[t-1,6]
    axis /= np.linalg.norm(axis)
    def project(d):
        return float(d.mean(axis=0)@axis)
    touch = project(poses[t+10000]-poses[t])
    natural = project(free[t//10+1000].astype(float)-free[t//10])
    official = project(poses[t+9999]-poses[t-1])
    return dict(touch=touch,natural=natural,diff=touch-natural,offset=touch-official)


if __name__=='__main__':
    rows=[]
    for seed in range(6):
        with np.load(REF.parent/f'crawl_v98/seed{seed}.npz') as z:
            free=z['nodes_um']
        for t,path in [(12000,REF/f'{seed}_original.npz'),(14500,DEST/f'{seed}.npz')]:
            with np.load(path) as z:
                row=compare(z['trace'],free,t)
            rows.append(dict(seed=seed,t=t,**row))
            print(seed,t,*np.round(list(row.values()),3))
    (DEST/'spontaneous.json').write_text(json.dumps(rows,indent=2))
