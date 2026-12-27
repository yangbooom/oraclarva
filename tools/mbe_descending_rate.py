"""Forward, MDN and cast differences on paired frozen j1 replays."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1/mbe_restore98/panel'
refs=json.loads((root/'report.json').read_text())
x=np.empty((6,2,2,2,2,2,5))
times=[]
for s,j,e,i,k,r in np.ndindex(x.shape[:-1]):
    tag=f'{s}-{("AB","BA")[j]}-{e}-{"AB"[i]}-{2*k-1}-{r}'
    with np.load(root/f'{tag}.npz') as z:
        a=z['events']
    assert a.shape==(20000,2,9)
    d=a[:,0]-a[:,1]
    w=d.sum(0)
    n=a[:,:,5:7].any(axis=2).sum(0)
    x[s,j,e,i,k,r]=w[3],w[2],n[0]-n[1],w[5]-w[6],w[7]+w[8]
    t=[]
    for v in (d[:,3],d[:,2],d[:,5:7].any(axis=1)):
        u=np.flatnonzero(v)
        t.append(int(u[0]) if u.size else 20000)
    assert t[2]==(refs[tag]['cast'] if refs[tag]['cast'] is not None else 20000)
    times.append(t)
delta=x[:,:,:,0]-x[:,:,:,1]
v=delta.mean(axis=(1,2,3))
print(v.mean(1),v.mean((0,1)))
print('both histories signs', (v<0).all(1).sum(0),(v>0).all(1).sum(0))
print('by source',v[:,:,:2])
f,m,c=np.array(times).T
for z in (f,m,np.minimum(f,m)):
    active=z<20000
    print('active, joint, cast alone, earlier,same,later',active.sum(),(active&(c<20000)).sum(),(~active&(c<20000)).sum(),
          ((z<c)&(c<20000)).sum(),((z==c)&active).sum(),((z>c)&active).sum())
for z in (f,m,c):
    print('active by seed',(z.reshape(6,-1)<20000).sum(1))
print('count diff',np.count_nonzero(x,axis=(0,1,2,3,4,5)))
assert np.array_equal(f<20000,m<20000)
for z in (f,m):
    print('lead ms',np.percentile((c-z)[c<20000],[0,50,100]))
for n in (0,1):
    z=x[...,n].reshape(-1)
    print('joint total differences',((z!=0)&(c<20000)).sum())
