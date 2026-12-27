"""Compare both retrieval odors under fixed training order after low-first turns."""
from collections import Counter
import json

import numpy as np
from audit_first_heading import ROOT, classify

WINDOW=1250


def read():
    data={}
    for slot,folder in enumerate(('indexed_memory98','indexed_second98'),1):
        source=ROOT/folder/'intact/paired'
        for s in range(6):
            meta=json.loads((source/f'{s}.json').read_text())
            assert (meta['seed'],meta['condition'],meta.get('reward_slot',1))==(s,'paired',slot)
            for trial in meta['trials']:
                g,o,k=(trial[key] for key in ('group','odor','sign'))
                order='AB' if (slot==1)==(g=='A+') else 'BA'
                key=s,order,o,g[0]==o,k
                with np.load(source/f'seed{s}/{g}{o}_{k}.npz') as z:
                    x=z['trace']
                r=classify(x,k)
                assert r['y_um']==trial['displacement_y_um'] and key not in data
                data[key]=r,x,trial['graph']
    assert len(data)==96
    return data


def measure(row):
    r,x,_=row
    start=r['ms5']
    assert start and start+WINDOW<=len(x)
    assert int(x[:start,45].astype(bool).sum())==1
    times=np.flatnonzero(x[start:start+WINDOW,45])
    return np.array([int(bool(times.size)),int(times[0]+1) if times.size else WINDOW,
                     int(r['center']==1),r['y_um']*r['first5']*np.sign(x[start-1,1]-x[start-1,4])])


def report():
    data=read()
    reasons=Counter()
    rows=[]
    for s in range(6):
        for order in ('AB','BA'):
            for o in 'AB':
                for k in (-1,1):
                    assert data[s,order,'A',True,k][2]==data[s,order,'B',False,k][2]
                    assert data[s,order,'B',True,k][2]==data[s,order,'A',False,k][2]
                signs=[[k for k in (-1,1) if data[s,order,o,r,k][0]['first5']==-1] for r in (True,False)]
                if signs==[[],[]]:
                    reasons['no low']+=1
                    continue
                if signs[0]!=signs[1] or len(signs[0])!=1:
                    reasons['unmatched']+=1
                    continue
                k=signs[0][0]
                trials=[data[s,order,o,r,d] for d in (k,-k) for r in (True,False)]
                assert [x[0]['first5'] for x in trials]==[-1,-1,1,1]
                if max(x[0]['ms5'] for x in trials)+WINDOW>20000:
                    reasons['short']+=1
                    continue
                t=trials[0][0]['ms5']
                same=all(x[0]['ms5']==t and np.array_equal(x[1][:t,:39],trials[0][1][:t,:39]) for x in trials)
                a,b,c,d=map(measure,trials)
                rows.append(dict(seed=s,order=order,odor=o,sign=k,same=same,
                                 values=[x.tolist() for x in (a,b,c,d)],low=(a-b).tolist(),
                                 interaction=(a-b-c+d).tolist()))
    print(reasons,len(rows))
    for same in (False,True):
        for odor in ('A','B','AB'):
            sub=[r for r in rows if (not same or r['same']) and r['odor'] in odor]
            print('exact only',same,odor,len(sub))
            if not sub:
                continue
            print('counts',np.array([r['values'] for r in sub]).sum(0)[:,[0,2]].T)
            for key in ('low','interaction'):
                byseed={s:np.mean([r[key] for r in sub if r['seed']==s],axis=0) for s in sorted({r['seed'] for r in sub})}
                print(key,byseed.keys(),np.round(list(byseed.values()),2),np.mean(list(byseed.values()),axis=0))
    (ROOT/'reward_recast98.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    report()
