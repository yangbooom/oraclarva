"""Replay matched odor-history emissions through isolated cast and steering circuits."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from uniform_order import DEST as UNIFORM, base, first
from probe_cross_square import summarize

SOURCE = UNIFORM.parent/'naive_ms98'
DEST = UNIFORM.parent/'naive_cast98'


def delay(counts,names):
    if counts.shape!=(20000,len(names)) or len(set(names))!=len(names):
        raise ValueError('wrong channel shape')
    channels=counts[:,[names.index(k) for k in ('left','right','PDM-DN')]]
    if not np.issubdtype(channels.dtype,np.integer) or channels.min()<0 or channels.max()>255:
        raise ValueError('invalid counts')
    out=np.zeros((20000,3),np.uint8)
    out[1:]=channels[:-1]
    return out


def run(exe,seed):
    folder=base.ROOT/f'data/local/research98/seed{seed}'
    if base.verify(folder)['seed']!=seed:
        raise ValueError('wrong seed')
    keys=[(slot,g,o,s) for slot in (1,2) for g in ('A+','B+')
          for o,s in [('A',0),('A',-1),('A',1),('B',-1),('B',1)]]
    inputs=[]
    for slot,g,o,s in keys:
        with np.load(SOURCE/f'{seed}-{slot}-{g}-{o}-{s}.npz') as z:
            inputs.append(delay(z['counts'],z['names'].tolist()))
    raw=subprocess.check_output([exe,folder/'cast'],input=np.stack(inputs).tobytes())
    out=np.frombuffer(raw,np.uint8).reshape(len(keys),20000,4)
    traces=dict(zip(keys,out))
    rows=[]
    for slot,g,o,s in keys:
        x=traces[slot,g,o,s]
        if s==0:
            with np.load(UNIFORM/f'{seed}_{slot}_{g}.npz') as ref:
                np.testing.assert_array_equal(x[:,:2].any(1),ref['trace'][:,45])
            continue
        if s==-1:
            blank=traces[slot,g,'A',0]
            net=(x.astype(float)+traces[slot,g,o,1])/2-blank
            rows.append(dict(seed=seed,slot=slot,group=g,odor=o,cast=float(net[:,:2].sum()),
                             a1=float(net[:,2].sum())))
    comparisons=[]
    for slot in (1,2):
        for o in 'AB':
            for s in (-1,1):
                a,b=traces[slot,'A+',o,s],traces[3-slot,'B+',o,s]
                comparisons.append(dict(seed=seed,slot=slot,odor=o,sign=s,
                                        cast=first((a[:,:2]!=b[:,:2]).any(1)),
                                        a1=first(a[:,2]!=b[:,2])))
    np.savez_compressed(DEST/f'{seed}.npz',events=out,keys=np.asarray(keys))
    return rows,comparisons,int(out[:,:,3].any(1).sum()),int(out[:,:,2].sum())


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'cast'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off',
                        *(base.ROOT/f'native/{k}.cpp' for k in ('lif_core','mobile_cast','naive_cast')),
                        '-o',exe],check=True)
        data=[run(exe,s) for s in range(6)]
    rows=[r for d in data for r in d[0]]
    pairs=[r for d in data for r in d[1]]
    result=dict(rows=rows,pairs=pairs,summary=summarize(rows,['cast','a1']),
                changed_by_cut=sum(d[2] for d in data),direct_ticks=sum(d[3] for d in data))
    (DEST/'report.json').write_text(json.dumps(result,indent=2))
    print(result['changed_by_cut'],result['direct_ticks'])
    for k in ('cast','a1'):
        print(k,sum(p[k] is not None for p in pairs),result['summary'][k]['B'])
