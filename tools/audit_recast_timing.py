"""Read archived B casts, sign reversal and forward waves at two fixed horizons."""
from collections import Counter
import json
import numpy as np
from audit_first_heading import ROOT,classify


def read(r,k):
    s,l,g=r['seed'],r['slot'],r['group']
    root=ROOT/('indexed_memory98' if l==1 else 'indexed_second98')
    with np.load(root/f'intact/paired/seed{s}/{g}B_{k}.npz') as z:
        x=z['trace']
    with np.load(ROOT/f'hjk_replay98/{s}-{l}-{g}-{k}.npz') as z:
        c=z['original'][:,5:]
    np.testing.assert_array_equal(x[:,45],c.any(1))
    if (c.sum(1)>1).any():
        raise ValueError('simultaneous casts')
    return x,c


def score(x,c,t,h):
    i=np.flatnonzero(x[:,45])[0]
    if i>t or i!=np.flatnonzero(c[:t+1].any(1))[-1]:
        raise ValueError('initial event mismatch')
    side=np.argmax(c[i])
    idx=np.flatnonzero(c[t+1:t+h+1].any(1))+t+1
    out=Counter(trials=1,next_cast=int(len(idx)>0))
    if len(idx):
        out['opposite']=int(np.argmax(c[idx[0]])!=side)
    y=x[t:t+h+1]
    a=np.unwrap(np.arctan2(y[:,1]-y[:,4],y[:,3]-y[:,0]))
    out['reverse']=int((np.degrees(a)*np.sign(a[0])<=-5).any())
    rev=np.flatnonzero(np.degrees(a)*np.sign(a[0])<=-5)
    if len(rev):
        out['no_prior_opposite']=int(not c[t+1:t+rev[0]+1,1-side].any())
        out['no_prior_cast']=int(not c[t+1:t+rev[0]+1].any())
    waves=[np.flatnonzero(y[1:,j])+1 for j in range(43,38,-1)]
    times=waves[0]
    out['a5']=int(len(times)>0)
    for arrivals in waves[1:]:
        times=[v for v in arrivals if any(300<=v-u<=900 for u in times)]
    out['complete']=int(bool(len(times)))
    return out


def main():
    panel=json.loads((ROOT/'hjk_movement98/mirror_prefix.json').read_text())
    assert len(panel)==24
    for h in (1250,5000):
        results=[Counter(),Counter()]
        included=Counter()
        for r in panel:
            t=r['turn']
            if t is None or t+h>=20000:
                continue
            a,b=read(r,1),read(r,-1)
            assert classify(a[0],1)['ms5']==classify(b[0],1)['ms5']==t+1
            side=classify(a[0],1)['first5']
            assert side==classify(b[0],1)['first5']
            np.testing.assert_array_equal(a[0][:t+1,:39],b[0][:t+1,:39])
            np.testing.assert_array_equal(a[1][:t+1],b[1][:t+1])
            included[r['seed']]+=1
            for j,args in enumerate((a,b) if side==1 else (b,a)):
                results[j].update(score(*args,t,h))
        print(h,included,results)


if __name__=='__main__':
    main()
