"""First-minus-second mirrored displacement after gap sugar versus omission."""
from pathlib import Path
import numpy as np
import json

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
gap=root/'matched_delay98'
x=np.zeros((6,2,3,2))
for s in range(6):
    meta=json.loads((root/'matched_movement98'/f'{s}.json').read_text())
    logs=json.loads((gap/f'{s}.json').read_text())
    for j,o in enumerate(('AB','BA')):
        for k in (-1,1):
            ref,=[r for r in meta if (r['order'],r['arm'],r['sign'])==(o,'omit',k)]
            for i,odor in enumerate(o):
                folder=root/('matched_a98' if odor=='A' else 'matched_movement98')
                for h,g in enumerate(('omit',o[0]+'+',o[1]+'+')):
                    base=folder if not h else gap/('movement' if odor=='A' else 'movement_b')
                    with np.load(base/f'{s}-{o}-{g}-{k}.npz') as z:
                        a=z['trace']
                        assert a.shape==(20000,46) and np.isfinite(a).all()
                        if h or odor=='A':
                            graph=ref['graph'] if not h else next(r['graph'] for r in logs if (r['order'],r['group'])==(o,g))
                            assert z['graph'].item()==graph and z['gy'].item()==5000*k
                            assert (z['channels'].item()==ref['channels'])==(odor=='B')
                    x[s,j,h,i]+=k*a[-1,1:39:3].mean()*1e6
v=x[...,0]-x[...,1]
u=v[:,:,0]
g=v[:,:,1:].mean(2)
for a in (u,g,g-u):
    print(np.c_[a,a.mean(1)].round(3),a.mean(0),a.mean(),(a.mean(1)>1e-8).sum(),(a>1e-8).all(1).sum())
print('events',v.mean(0), (v[:,:,1:]-u[:,:,None]).mean((0,1)))
print('per event', (v[:,:,1:]-u[:,:,None]).mean(1).round(2))
print('zero checks',u.mean(1),g.mean(1))
