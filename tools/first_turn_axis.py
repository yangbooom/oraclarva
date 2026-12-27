"""Partition mirror displacement at a common first turn and individual turns."""
import json
from collections import Counter

import numpy as np
from reward_body_axis import ROOT,read,split


def turn(x):
    angle=np.degrees(np.arctan2(x[:,1]-x[:,4],x[:,3]-x[:,0]))
    hits=np.flatnonzero(np.abs(angle)>=5)
    return int(hits[0])+1 if len(hits) else len(x)


def parts(x,t):
    assert 1<=t<=len(x)==20000
    end=min(t+1000,len(x))
    cumulative=np.stack([split(x[:t]),split(x[:end]),split(x)])
    return np.diff(cumulative,axis=0,prepend=np.zeros((1,6)))


def panel(mode,ref):
    rows=[]
    for s in range(6):
        for i in (1,2):
            xs=[read(s,slot,g,k,mode)[0] for slot,g in ((i,'A+'),(3-i,'B+')) for k in (1,-1)]
            times=list(map(turn,xs))
            row=dict(seed=s,order='AB' if i==1 else 'BA',times=times)
            for kind in ('common','own'):
                cuts=[min(times)]*4 if kind=='common' else times
                a,b,c,d=[parts(x,t) for x,t in zip(xs,cuts,strict=True)]
                v=(a-b-c+d)*(1 if mode=='A' else -1)
                np.testing.assert_allclose(v[:,0],v[:,1:5].sum(1),atol=1e-9,rtol=0)
                row[kind]=v.tolist()
            rows.append(row)
    print(mode,Counter('none' if min(r['times'])==20000 else 'same' if len(set(r['times']))==1 else 'mixed' for r in rows))
    for kind in ('common','own'):
        scores=np.stack([r[kind] for r in rows]).reshape(6,2,3,6).mean(1)
        np.testing.assert_allclose(scores.sum(1),ref,atol=1e-9,rtol=0)
        print(kind,np.round(scores.mean(0),4),'late +',np.sum(scores[:,2]>0,axis=0))
    return rows


if __name__=='__main__':
    ref=json.loads((ROOT/'reward_axis98.json').read_text())
    out={mode:panel(mode,ref[mode]) for mode in ('A','B','onset')}
    (ROOT/'first_turn_axis98.json').write_text(json.dumps(out,indent=2))
