"""Use the same original body histories to compare learned and restored PDM drive."""
import json
import numpy as np
from recast_gain import DEST,FIRST,gate


def run():
    rows=json.loads((FIRST.parent/'hjk_movement98/after_sweep.json').read_text())
    out={}
    for r in rows:
        s,l,g,d=(r[k] for k in ('seed','slot','group','side'))
        tag=f'{s}-{l}-{g}'
        values=[]
        for k in (0,d,-d):
            with np.load(FIRST.parent/f'hjk_replay98/{tag}-{k}.npz') as z:
                a,b=z['original'],z['restored']
            start=int(np.flatnonzero(a[:,5:].any(1))[0])+1
            if k==0:
                event=start
                previous=np.array_equal(a[:start,5:],b[:start,5:])
            assert start==event and start+1000<=len(a)
            values.append([gate(x[:start+1000,4])[start:].mean() for x in (a,b)])
        v=np.array(values)
        delta=v[:,0]-v[:,1]
        out[s,l,g]=dict(tag=tag,previous_cast_match=previous,
            high=float(delta[1]-delta[0]),low=float(delta[2]-delta[0]),raw=v.tolist())
    return out


if __name__=='__main__':
    data=run()
    print('matched cast prefix',sum(x['previous_cast_match'] for x in data.values()),len(data))
    for arm in ('high','low'):
        v=np.array([[data[s,l,'B+'][arm]-data[s,3-l,'A+'][arm] for l in (1,2)] for s in range(5)])
        print(arm,v,v.mean(1),v.mean())
    (DEST/'memory.json').write_text(json.dumps(list(data.values()),indent=2))
