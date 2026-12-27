"""Compare seed 0 B negative gradients from first A1 to shared and final times."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1/matched_movement98'
paths = sorted(root.glob('0-*--1.npz'))
assert len(paths)==6
for path in paths:
    with np.load(path) as z:
        x=z['trace']
    events=[np.flatnonzero(x[:,i]) for i in range(39,46)]
    assert events[6].tolist()==[1172] and [v[0] for v in events[1:5]]==[3220,2643,2064,1477]
    t=events[0][0]
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    c=p.mean(1)
    def angle(i,j):
        v=p[:,i]-p[:,j]
        return np.degrees(np.unwrap(np.arctan2(v[:,1],v[:,0])))
    head,body=angle(0,3),angle(6,12)
    print(path.stem,events[5][events[5]>t],events[4][1:])
    for u in (t,5000,13000,15000,19999):
        print(u,np.round([*(c[u]-c[t]),p[u,12,1]-p[t,12,1],head[u],body[u],c[u,1]],1))
