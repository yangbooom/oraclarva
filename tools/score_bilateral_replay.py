"""Summarize per-tick bilateral differences and cast-relative latencies."""
import json
import numpy as np
from replay_bilateral import DEST


def first(values):
    hits=np.flatnonzero(values)
    return int(hits[0]) if len(hits) else None


def score(x,y):
    if x.shape!=(40000,54) or y.shape!=(40000,24):
        raise ValueError('incomplete trial')
    flags=dict(cast=x[:,45],down=y[:,0],a1=y[:,1],thorax=y[:,2],axial=y[:,3],
               motor=y[:,4:14].any(1),control=y[:,14:].any(1))
    timing={k:first(v) for k,v in flags.items()}
    times={k:int(np.count_nonzero(v)) for k,v in flags.items()}
    return dict(first=timing,ms=times,
                motor_ms=(y[:,4:14]!=0).sum(0).tolist(),control_ms=(y[:,14:]!=0).sum(0).tolist())


if __name__=='__main__':
    data={}
    for arm in ('01','00','11','10'):
        rows=[]
        for s in range(6):
            with np.load(DEST/f'{s}_{arm}.npz') as x,np.load(DEST/f'bilateral_{s}_{arm}.npz') as y:
                r=score(x['x'],y['y'])
            rows.append(r)
        data[arm]=rows
        print(arm,{k:sum(r['ms'][k] for r in rows) for k in rows[0]['ms']})
        if arm[0]=='1':
            for r in rows:
                t=r['first']
                print([None if v is None else v-t['cast'] for v in t.values()])
    (DEST/'bilateral.json').write_text(json.dumps(data,indent=2))
