"""Uniform-subtracted reward contrasts of archived dVNC_to_A8_A9 spikes."""
import json
import numpy as np
from audit_first_heading import ROOT


def forward(z):
    j=z['names'].tolist().index('forward')
    assert z['sizes'][j]==29
    return z['counts'][...,j].astype(np.int64)


def load(seed,mode):
    d={}
    if mode=='path':
        paths={}
        for slot in (1,2):
            for g in ('A+','B+'):
                for odor,k in [('A',0),('A',-1),('A',1),('B',-1),('B',1)]:
                    with np.load(ROOT/f'naive_ms98/{seed}-{slot}-{g}-{odor}-{k}.npz') as z:
                        c=z['concentration']
                        np.testing.assert_array_equal(c,paths.setdefault((odor,k),c))
                        d[slot,g,odor,k]=forward(z)
        def read(slot,g,o):
            return np.stack([d[slot,g,o,k]-d[slot,g,'A',0] for k in (-1,1)])
    else:
        with np.load(ROOT/f'indexed_cast_time98/{seed}.npz') as z:
            d={tuple(k):v for k,v in zip(z['keys'].tolist(),forward(z),strict=True)}
        def read(slot,g,o):
            net=d[str(slot),g,mode,o]-d[str(slot),g,'blank','A']
            assert not np.any(net[:1000])
            return net[None,1000:3000]
    return np.array([[[read(i,'A+',o),read(3-i,'B+',o)] for i in (1,2)] for o in 'AB'])


def report(mode):
    x=np.stack([load(s,mode) for s in range(6)])  # seed, odor, order, group, field, ms
    assert x.shape==(6,2,2,2,2 if mode=='path' else 1,20000 if mode=='path' else 2000)
    hz=1000/(29*x.shape[-1])
    diff=(x[:,:,:,0]-x[:,:,:,1])*np.array([1,-1])[None,:,None,None,None]
    ref=(ROOT/'naive_path98/report.json' if mode=='path' else ROOT/'indexed_signal98/report.json')
    reference=json.loads(ref.read_text())
    if mode!='path':
        reference=reference[mode+'_net']
    out={}
    for j,o in enumerate(('A','B','combined')):
        a=diff[:,j] if j<2 else diff.sum(1)
        values=a.sum(-1).mean((1,2))*hz/(2 if j==2 else 1)
        np.testing.assert_allclose(values,reference['forward'][o]['delta'],rtol=0,atol=1e-12)
        active=np.any(a!=0,axis=-1)
        row=dict(delta=values.tolist(),mean=float(values.mean()),positive=int(sum(values>0)),
                 negative=int(sum(values<0)),active=int(active.sum()),
                 cancelled=int((active&(a.sum(-1)==0)).sum()))
        if j<2:
            resp=x[:,j].sum(-1).mean((0,1,3))*hz
            row.update(reward=float(resp[j]),other=float(resp[1-j]))
        out[o]=row
        print(mode,o,row)
    v=np.array([out[o]['delta'] for o in 'AB'])
    print('joint + / -',np.all(v>0,axis=0).sum(),np.all(v<0,axis=0).sum())
    return out


if __name__=='__main__':
    result={m:report(m) for m in ('square','triangle','path')}
    (ROOT/'reward_forward98.json').write_text(json.dumps(result,indent=2))
