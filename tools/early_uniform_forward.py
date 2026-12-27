"""Check which early trained-graph differences precede odor-dependent drive."""
from collections import Counter
import json

import numpy as np
from audit_first_heading import ROOT
from audit_hjk_sensory import NAMES,first


def read(seed,slot,g,k,mode):
    tag=f'{seed}-{slot}-{g}'
    with np.load(ROOT/f'uniform_order98/{seed}_{slot}_{g}.npz') as z:
        u,graph=z['trace'],str(z['graph'])
    def signals(sign):
        with np.load(ROOT/f'hjk_replay98/{tag}-{sign}.npz') as z:
            assert tuple(z['names'])==NAMES
            return z['original']
    blank=signals(0)
    np.testing.assert_array_equal(blank[:,5:].any(1),u[:,45])
    if mode=='onset':
        with np.load(ROOT/f'odor_onset98/{tag}-{k}.npz') as z:
            assert str(z['graph'])==graph
            x=z['trace']
        y=x[:,46:].astype(np.int64)
        x=x[:,:46]
        np.testing.assert_array_equal(x[:1000],u[:1000])
        np.testing.assert_array_equal(y[:1000],blank[:1000])
    else:
        src=ROOT/('indexed_memory98' if slot==1 else 'indexed_second98')/'intact/paired'
        meta=json.loads((src/f'{seed}.json').read_text())
        assert {r['graph'] for r in meta['trials'] if r['group']==g}=={graph}
        with np.load(src/f'seed{seed}/{g}{mode}_{k}.npz') as z:
            x=z['trace']
        y=signals(k) if mode=='B' else None
    if y is not None:
        np.testing.assert_array_equal(y[:,5:].any(1),x[:,45])
    return x[:,:39],u[:,:39],y,blank,x[:,39:46]


def measure(a,b,mode):
    x,u,y,p,events=a
    z,v,w,q,other=b
    xyz=first((x!=z).any(1))
    micron=first((np.linalg.norm((x-z).reshape(-1,13,3),axis=2)>=1e-6).any(1))
    field=first(((x!=u)|(z!=v)).any(1))
    result=dict(xyz=xyz,micron=micron,field=field,cast=first(events[:,6]!=other[:,6]),
                axial=first((events[:,:6]!=other[:,:6]).any(1)))
    if mode!='A':
        background=p-q
        net=y-w-background
        result.update(blank_forward=first(background[:,3]),cue_forward=first(net[:,3]),
                      cue_any=first(net.any(1)),any_forward=first((y!=w)[:,3]),
                      cue_either=first(((y!=p)|(w!=q)).any(1)),
                      blank_other=first(np.delete(background,3,axis=1).any(1)))
    return result


def main():
    out={}
    for mode in ('A','B','onset'):
        rows=[dict(seed=s,order='AB' if i==1 else 'BA',sign=k,
                   **measure(read(s,i,'A+',k,mode),read(s,3-i,'B+',k,mode),mode))
              for s in range(6) for i in (1,2) for k in (-1,1)]
        out[mode]=rows
        for endpoint in ('xyz','micron'):
            valid=[r for r in rows if r[endpoint] is not None]
            def seen(r,key):
                return r[key] is not None and r[key]<=r[endpoint]
            print(mode,endpoint,len(valid),'same as blank',[(r['seed'],r['order'],r['sign']) for r in valid if not seen(r,'field')])
            if mode=='A':
                continue
            print('blank forward, net forward, field, any cue',Counter(tuple(seen(r,k) for k in ('blank_forward','cue_forward','field','cue_either')) for r in valid))
            print('blank other',sum(seen(r,'blank_other') for r in valid),'first forward is blank',sum(r['any_forward']==r['blank_forward'] and seen(r,'any_forward') for r in valid))
    (ROOT/'early_uniform_forward98.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
