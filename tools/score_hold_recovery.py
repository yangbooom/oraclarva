"""Verify crossed A1 interventions, including the temporal order of startup."""
from hold_recovery import TARGET,OUT,DEST,validate,np,trains
import json


def first_tick(x):
    events=np.flatnonzero(x)
    return int(events[0]) if events.size else None


def score(s,direct,hold):
    if hold:
        with np.load(TARGET/f'{s}_{direct}.npz') as z:
            x=z['x']
        validate(s,direct,x)
    elif direct:
        with np.load(OUT/f'{s}_1.npz') as z:
            x=z['x']
    else:
        with np.load(DEST/'descending_lesion'/f'{s}.npz') as z:
            x=z['trace']
    assert len(x)==40000
    r=first_tick(x[:,54 if x.shape[1]==55 else 60])
    a=first_tick(x[:,39])
    return dict(seed=s,direct_cut=direct,hold_cut=hold,recovery=r,a1=a,a2=first_tick(x[:,40]),
                lag=None if r is None or a is None else r-a,
                a6=int(x[:,44].sum()),complete=len(trains(x)))


if __name__=='__main__':
    rows=[]
    for d,h in [(0,0),(1,0),(0,1),(1,1)]:
        group=[score(s,d,h) for s in range(6)]
        print(d,h,[r['lag'] for r in group],*[sum(r[k] for r in group) for k in ['a6','complete']])
        rows.extend(group)
    (TARGET/'summary.json').write_text(json.dumps(rows,indent=2))
