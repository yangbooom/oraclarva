"""Matched movement before a first completed wave, initiation or any axial spike."""
import json

import numpy as np
from reward_body_axis import ROOT,split
from score_pregoro import trains


def read(seed,slot,g,odor,k):
    folder=ROOT/('indexed_memory98' if slot==1 else 'indexed_second98')/'intact/paired'
    with np.load(folder/f'seed{seed}/{g}{odor}_{k}.npz') as z:
        x=z['trace']
    trial,=[r for r in json.loads((folder/f'{seed}.json').read_text())['trials']
            if (r['group'],r['odor'],r['sign'])==(g,odor,k)]
    assert x.shape==(20000,46) and sum(map(float,x[-1,1:39:3]))/13*1e6==trial['displacement_y_um']
    paths=trains(x)
    # Exhaustive reachability also covers overlapping candidates.
    reach=np.flatnonzero(x[:,43])
    for j in range(42,38,-1):
        reach=np.array([t for t in np.flatnonzero(x[:,j]) if np.any((t-reach>=300)&(t-reach<=900))])
    assert (int(reach[0]) if reach.size else None)==(paths[0][-1] if paths else None)
    def first(mask):
        hits=np.flatnonzero(mask)
        return int(hits[0]) if hits.size else len(x)
    times=dict(complete=paths[0][-1] if paths else len(x),A5=first(x[:,43]),
               axial=first(x[:,39:45].any(1)),endpoint=len(x))
    return x[:,:39],times,dict(toward_um=k*trial["displacement_y_um"],
                               counts=x[:,39:46].sum(0).astype(int).tolist())


def panel(o):
    rows=[]
    for s in range(6):
        for i in (1,2):
            seq=[read(s,j,g,o,k) for j,g in ((i,'A+'),(3-i,'B+')) for k in (1,-1)]
            times=[r[1] for r in seq]
            row=dict(seed=s,order='AB' if i==1 else 'BA',times=times,trials=[r[2] for r in seq])
            for key in times[0]:
                n=min(r[key] for r in times)
                assert n>0
                a,b,c,d=[split(x[:n]) for x,_,_ in seq]
                direction=1 if o=='A' else -1
                diff=(a-b-c+d)*direction
                np.testing.assert_allclose(diff[0],sum(diff[1:5]),atol=1e-9,rtol=0)
                row[key]=dict(ms=n,mirror=diff.tolist())
                if key=='endpoint':
                    row['signed_pair']=[((a-c)*direction).tolist(),((d-b)*direction).tolist()]
            rows.append(row)
    for key in ('complete','A5','axial','endpoint'):
        m=np.array([r[key]['mirror'] for r in rows]).reshape(6,2,6).mean(1)
        print(o,key,'mean',m.mean(0).round(3),'seeds',m[:,0].round(3))
        if key=='endpoint':
            np.testing.assert_allclose(m,json.loads((ROOT/'reward_axis98.json').read_text())[o],atol=1e-9,rtol=0)
            continue
        valid=np.array([[t[key]==20000 for t in r['times']] for r in rows])
        paired=valid[:,:2]&valid[:,2:]
        pairs=np.array([r['signed_pair'] for r in rows])[paired]
        print('absent, pairs, quartets',valid.sum(),paired.sum(),valid.all(1).sum(),'pair Y',pairs[:,0].round(3))
        print('ms range',min(r[key]['ms'] for r in rows),max(r[key]['ms'] for r in rows))
    return rows


if __name__=='__main__':
    out={o:panel(o) for o in 'AB'}
    (ROOT/'reward_wave_free98.json').write_text(json.dumps(out,indent=2))
