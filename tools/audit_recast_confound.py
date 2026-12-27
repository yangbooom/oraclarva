"""Confound audit on archived low-first B trials. No circuit or physics replay."""
from collections import Counter
import json
import numpy as np
from audit_recast_timing import ROOT,read,classify


def first(mask):
    ticks=np.flatnonzero(mask)
    return int(ticks[0]) if ticks.size else None


def trains(x):
    paths=[(t,t) for t in np.flatnonzero(x[:,43])]
    for i in range(42,38,-1):
        paths=[(a,b) for a,t in paths for b in np.flatnonzero(x[:,i]) if 300<=b-t<=900]
    return paths


def audit():
    records=[]
    for r in json.loads((ROOT/'hjk_movement98/mirror_prefix.json').read_text()):
        for k in (-1,1):
            x,c=read(r,k)
            m=classify(x,k)
            if m['first5']!=-1:
                continue
            assert m['center'] and m['ms5']==r['turn']+1
            t=r['turn']
            i=first(c.any(1))
            side=int(c[i].argmax())
            assert c[:t+1].sum()==1 and not (c.sum(1)>1).any()
            y=x[t+1:]
            z=c[t+1:]
            nxt=first(z.any(1))
            opp=first(z[:,1-side])
            xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
            def rotated(a,b):
                vec=xy[:,a]-xy[:,b]
                return k*np.degrees(np.unwrap(np.arctan2(vec[:,1],-vec[:,0])))[t+1:]>=5
            flip=first(rotated(0,1))
            rear=first(rotated(6,12))
            cy=k*xy[t:,:,1].mean(1)*1e6
            low=first(cy<=-1)
            if low is None:
                raise ValueError('no low position')
            comeback=first(cy[low+1:]>=1)
            center=None if comeback is None else low+comeback
            waves=trains(y)
            records.append(dict(seed=r['seed'],slot=r['slot'],group=r['group'],high=int(m['center']>0),
                  side=side,k=k,t=t,firing=i,exposure=len(y),next=nxt,opp=opp,flip=flip,rear=rear,
                  first_opposite=nxt is not None and nxt==opp,center=center,
                  tail=bool(k*xy[-1,12,1]>=1e-6),wave=min((b for a,b in waves),default=None),
                  started_prior=flip is not None and any(a<flip for a,b in waves),
                  low=low,cy0=round(float(cy[0]),2),cymin=round(float(cy.min()),2),
                  cyend=round(float(cy[-1]),2),firsttrain=min((a for a,b in waves),default=None),
                  a5=first(y[:,43]),wave_after=flip is not None and any(a>flip for a,b in waves)))
    assert len(records)==20
    return records


if __name__=='__main__':
    records=audit()
    for r in records:
        print(json.dumps(r,default=int))
    for high in [1,0]:
        rows=[r for r in records if r['high']==high]
        for key in ['seed','side','k','slot','group','tail','first_opposite','started_prior','wave_after']:
            print(high,key,Counter(r[key] for r in rows))
        print('time range',min(r['exposure'] for r in rows),max(r['exposure'] for r in rows))
        for horizon in [5000,None]:
            a=[r for r in rows if horizon is None or r['exposure']>=horizon]
            print(horizon,len(a),{key:int(sum(r[key] is not None and (horizon is None or r[key]<horizon)
                   for r in a)) for key in ['next','opp','flip','rear','center','wave','low','firsttrain','a5']})
