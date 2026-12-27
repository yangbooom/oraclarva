"""Matched odor-selective displacement minus omission, by training order."""
from pathlib import Path
import json
import numpy as np
from indexed_kinematics import components

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
fields=('center','forward','backward','lateral')
x=np.zeros((6,2,3,2,4))
for s in range(6):
    refs=json.loads((root/'matched_movement98'/f'{s}.json').read_text())
    for j,h,i in np.ndindex(2,3,2):
        order=('AB','BA')[j]
        arm=('A+','B+','omit')[h]
        for k in (-1,1):
            ref,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(order,arm,k)]
            path=root/('matched_a98','matched_movement98')[i]/f'{s}-{order}-{arm}-{k}.npz'
            with np.load(path) as z:
                m=components(z['trace'])
                if i:
                    assert ref['metrics']==m
                else:
                    assert z['graph'].item()==ref['graph'] and z['gy'].item()==5000*k
                    assert z['channels'].item()!=ref['channels']
            x[s,j,h,i]+=k*np.array([m[f] for f in fields])
delta=x[:,:,:2]-x[:,:,2:3]
d=delta[:,:,:,0]-delta[:,:,:,1]
d[:,:,1]*=-1
np.testing.assert_allclose(d[...,0],d[...,1:].sum(-1),atol=1e-8)
np.testing.assert_allclose(d.sum(2),(x[:,:,0,0]-x[:,:,1,0])+(x[:,:,1,1]-x[:,:,0,1]),atol=1e-8)
for h in range(2):
    a=d[:,:,h]
    print('AB, BA, mean',a.mean(0).round(3),a.mean((0,1)).round(3))
    print('positive, both+, both-, opposite', (a.mean(1)>0).sum(0),(a>0).all(1).sum(0),(a<0).all(1).sum(0),(a.prod(1)<0).sum(0))
    print('seed center AB BA mean, fwd back lat',np.c_[a[:,:,0],a.mean(1)].round(3))
    print('own,other',delta[:,:,h,h,0].mean(),delta[:,:,h,1-h,0].mean())
print('joint', (d.mean(1)>0).all(1).sum(0))
