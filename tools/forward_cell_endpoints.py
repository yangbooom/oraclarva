"""First differing forward cell and observed end position. No cell intervention."""
from pathlib import Path
import json
import numpy as np
from collections import Counter

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
panel=root/'matched_odor_cross98'
rows=json.loads((panel/'forward_odor.json').read_text())
assert len(rows)==48
for r in rows:
    s,o,k,d,g=[r[key] for key in ('seed','order','k','odor','arm')]
    v=[]
    y=[]
    for arm in ('omit',g):
        with np.load(panel/'forward_cells'/f'{s}-{o}-{k}-{arm}-{d}-{d}.npz') as z:
            if not v:
                ids=z['ids']
            np.testing.assert_array_equal(ids,z['ids'])
            v.append(z['cells'].astype(int))
        folder=root/('matched_a98' if d=='A' else 'matched_movement98')
        with np.load(folder/f'{s}-{o}-{arm}-{k}.npz') as z:
            y.append(z['trace'][-1,1:39:3].mean()*1e6)
    delta=v[1]-v[0]
    t=np.flatnonzero(delta.sum(1))[0]
    assert t==r['first'] and abs(delta[t]).sum()==1
    cell=int(ids[np.flatnonzero(delta[t])[0]])
    r.update(cell=cell,category=cell if cell in (234,326) else 'other',
             value=k*(y[1]-y[0]),own=g[0]==d)
print(Counter(r['cell'] for r in rows))
for group in (234,326,'other','all',756):
    for arm in ('A+','B+'):
        q=[r for r in rows if r['arm']==arm and (group=='all' or r['category']==group or r['cell']==group)]
        x=np.zeros((6,2))
        for r in q:
            x[r['seed'],int(not r['own'])]+=r['value']/2
        score=x[:,0]-x[:,1]
        print(group,arm,len(q),sum(r['own'] for r in q),x.mean(0).round(3),round(score.mean(),3),score.round(3))
        if group=='all':
            assert abs(score.mean()-{'A+':26.934,'B+':36.954}[arm])<.00051
print('326',[(r['seed'],r['order'],r['k'],r['odor'],r['arm'],r['value']) for r in rows if r['cell']==326])
