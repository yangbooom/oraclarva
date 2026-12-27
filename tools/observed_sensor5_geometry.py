"""Check observed sensor spikes including missed and right-censored A1 responses."""
import json
from collections import Counter
from pair_cut_sensor5 import base,geometry,terms,np,trains

rows=json.loads((base/'sensor5.json').read_text())
assert len(set(tuple(r['key']) for r in rows))==len(rows)==144
events=[]
for r in rows:
    d,s,o,g,k=r['key']
    with np.load(base/f'{d}-{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    v=terms(x,*geometry(s))
    complete={w[-1] for w in trains(x)}
    np.testing.assert_array_equal(np.flatnonzero(x[:,39]),r['a1'])
    assert set(r['a1'])<={u+572 for u in r['s5']}
    for i,u in enumerate(r['s5']):
        t=u+572
        kind='censored' if t>=len(x) else ('missing' if t not in r['a1'] else
             'full' if t in complete else 'partial')
        gap=u-r['s5'][i-1] if i else None
        assert u>=172 and (gap is None or gap>=5008)
        events.append((kind,'first' if not i else '5008' if gap==5008 else 'longer',v[u],(v[u-172:u+1]==1).sum(0)))
        if kind in ('missing','censored') or (i and t==r['a1'][0] if r['a1'] else False):
            print(r['key'],u,gap,kind,v[u],events[-1][-1])
print(Counter((a,b) for a,b,_,_ in events))
for mode in ('first','5008','longer'):
    a=[(v==1,w==173) for _,b,v,w in events if b==mode]
    print(mode,len(a),np.sum(a,axis=0))
