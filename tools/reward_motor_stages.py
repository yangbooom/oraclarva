"""Trace first cancellation of trained-group contrasts in archived motor events."""
from collections import Counter
import json
import numpy as np
from audit_first_heading import ROOT
from early_uniform_forward import read
from score_pregoro import trains


def events(x,dn):
    assert x.shape==(20000,7)
    wave=np.zeros(len(x),dtype=np.int64)
    for path in trains(np.column_stack((np.zeros((len(x),39),dtype=np.int8),x))):
        wave[path[-1]]=1
    groups=[x[:,5],x[:,4],wave]
    if dn is not None:
        groups.insert(0,dn[:,3])
    return np.column_stack(groups).astype(np.int64)


def net(seed,slot,g,k,mode):
    x,_,y,b,e=read(seed,slot,g,k,mode)
    with np.load(ROOT/f'uniform_order98/{seed}_{slot}_{g}.npz') as z:
        u=z['trace'][:,39:46]
    return events(e,y)-events(u,None if y is None else b),sum(map(float,x[-1,1:39:3]))/13*1e6


def panel(mode):
    names=['forward','A6','A5','complete'] if mode!='A' else ['A6','A5','complete']
    rows=[]
    for s in range(6):
        for i in (1,2):
            for k in (-1,1):
                a,ya=net(s,i,'A+',k,mode)
                b,yb=net(s,3-i,'B+',k,mode)
                d=1 if mode=='A' else -1
                x=(a-b)*d
                rows.append(dict(seed=s,order='AB' if i==1 else 'BA',sign=k,
                                 delta=x.sum(0).tolist(),ticks=np.count_nonzero(x,axis=0).tolist(),
                                 directed=k*(ya-yb)*d))
    for key in ('ticks','delta'):
        v=np.array([r[key] for r in rows])
        print(mode,key,'distinct',np.count_nonzero(v,axis=0),'first zero',
              Counter(next((n for n,val in zip(names,r) if not val),'none') for r in v))
        if key=='delta':
            print('seed values',v.reshape(6,4,-1).mean(1))
            print('aggregate',v.mean(0),'positive,negative',np.sum(v.reshape(6,4,-1).mean(1)>0,0),
                  np.sum(v.reshape(6,4,-1).mean(1)<0,0))
    print('mirror',np.mean([r['directed'] for r in rows])*2)
    return dict(names=names,rows=rows)


if __name__=='__main__':
    out={m:panel(m) for m in ('A','B','onset')}
    (ROOT/'reward_motor_stages98.json').write_text(json.dumps(out,indent=2))
