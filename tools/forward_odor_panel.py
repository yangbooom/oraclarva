"""Symmetric fixed-pose forward-only comparisons on all omission histories."""
from forward_odor_prefix import (DEST,A,SOURCE,np,json,order,Path,tempfile,
                                 subprocess,ThreadPoolExecutor)
from itertools import product


def run(exe,key):
    s,o,k,d=key
    data=np.empty((20000,59))
    with np.load((A if d=='A' else SOURCE)/f'{s}-{o}-omit-{k}.npz') as z:
        data[:,:46]=z['trace']
    hashes=set()
    for i,(odor,g) in enumerate(product('AB',('omit','A+','B+'))):
        with np.load(DEST/f'{s}-{o}-{k}-{g}-{odor}-{d}.npz') as z:
            hashes.add(str(z['history']))
            x=z['events']
            if g=='omit' and odor==d:
                data[:,46:53]=x[:,:7]
            data[:,53+i]=x[:,3]
    assert len(hashes)==1 and np.isfinite(data).all()
    folder=order.ROOT/f'data/local/research98/seed{s}'
    raw=subprocess.check_output([exe,folder,'0' if d=='A' else '3'],input=data.tobytes())
    times=np.fromstring(raw,sep=' ',dtype=int).reshape(2,2)
    assert ((times>=0)&(times<=20000)).all()
    return times


def preference(t):
    return np.stack((t[...,1,0]-t[...,0,0],t[...,0,1]-t[...,1,1]),axis=-1)


if __name__=='__main__':
    keys=list(product(range(6),('AB','BA'),(-1,1),'AB'))
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=order.build(Path(tmp),driver='forward_odor_panel')
        t=np.stack(list(pool.map(lambda key:run(exe,key),keys)))
    for r in json.loads((DEST/'forward_odor.json').read_text()):
        idx=keys.index(tuple(r[k] for k in ('seed','order','k','odor')))
        i='AB'.index(r['odor'])
        col=t[idx,:,'AB'.index(r['arm'][0])]
        a,b=r['times'][:2]
        assert col[i]==a and (col[1-i]==b if b>=0 else col[1-i]>a)
    v=preference(t).reshape(6,8,2).mean(1)
    print(v,v.mean(0),(v>0).all(1).sum(),(t==20000).sum(0))
    np.savez_compressed(DEST/'forward_panel.npz',keys=keys,times=t,seed=v)
