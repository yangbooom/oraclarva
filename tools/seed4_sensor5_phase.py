"""Verify segment and sensor timing at seed-4 minimum-interval restarts."""
import json
from collections import defaultdict
from pair_cut_sensor5 import base,np,trains

groups=defaultdict(list)
for r in json.loads((base/'sensor5.json').read_text()):
    d,s,o,g,k=r['key']
    if s!=4 or 5008 not in np.diff(r['s5']):
        continue
    assert r['focus'] and k==-1 and g in ('A+','omit')
    with np.load(base/f'{d}-{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    assert not trains(x)
    a=np.stack([np.flatnonzero(x[:,col]) for col in range(43,38,-1)],axis=1)
    sensor=np.array(r['s5'])
    np.testing.assert_array_equal(sensor,[5094,10102,15110])
    np.testing.assert_array_equal(a[:,4],sensor+572)
    for j,line in enumerate(a):
        intervals=np.diff(line[:4])
        assert ((300<=intervals)&(intervals<=900)).all()
        a2=line[3]
        lo,hi=a2+300-572,a2+900-572
        assert not ((sensor>=lo)&(sensor<=hi)).any()
        assert hi+572<len(x)
        age=hi-sensor[j]
        ratio=3.35*np.exp(-age/4000)
        assert ratio>1
        groups[d,j].append([*line[:4],lo,hi,age,ratio,sensor[j]+5008-hi,
                            line[4]-line[0],line[4]-a2])
assert len(groups)==6
for key,rows in sorted(groups.items()):
    assert len(rows)==4
    print(key,np.min(rows,axis=0).round(4),np.max(rows,axis=0).round(4))
