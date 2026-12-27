"""Exchange delayed candidate and remaining forward signals independently."""
from forward_odor_panel import (DEST,A,SOURCE,np,order,Path,tempfile,subprocess,
                                ThreadPoolExecutor,product,preference)

CANDIDATES=(234,326,731,794,2062,795)


def partition(ids,cells):
    select=np.isin(ids,CANDIDATES)
    if len(set(ids))!=29 or len(ids)!=29 or select.sum()!=6 or cells.shape[1]!=29:
        raise ValueError('unexpected forward layout')
    return np.stack([cells[:,mask].sum(1,dtype=np.int64) for mask in (select,~select)],axis=1)


def exchanges(parts):
    # odor, group (omit/A+/B+), tick, population
    base=parts[:,:1]
    delta=parts-base
    total=base.sum(-1)
    return np.stack((total+delta[...,0],total+delta[...,1],parts.sum(-1)))


def run(exe,key,*,partitioner=partition,exchange=exchanges,groups=2):
    s,o,k,d=key
    data=np.empty((20000,59))
    with np.load((A if d=='A' else SOURCE)/f'{s}-{o}-omit-{k}.npz') as z:
        data[:,:46]=z['trace']
    parts=np.empty((2,3,20000,groups),dtype=np.int64)
    histories=set()
    for i,(odor,g) in enumerate(product('AB',('omit','A+','B+'))):
        name=f'{s}-{o}-{k}-{g}-{odor}-{d}.npz'
        with np.load(DEST/'forward_cells'/name) as z:
            p=partitioner(z['ids'],z['cells'])
        parts[i//3,i%3]=p
        with np.load(DEST/name) as z:
            x=z['events']
            histories.add(str(z['history']))
            np.testing.assert_array_equal(p.sum(1),x[:,3])
            if g=='omit' and odor==d:
                data[:,46:53]=x[:,:7]
    assert len(histories)==1
    folder=order.ROOT/f'data/local/research98/seed{s}'
    times=[]
    for inputs in exchange(parts):
        data[:,53:]=inputs.reshape(6,-1).T
        assert np.isfinite(data).all()
        raw=subprocess.check_output([exe,folder,'0' if d=='A' else '3'],input=data.tobytes())
        times.append(np.fromstring(raw,sep=' ',dtype=int).reshape(2,2))
    return np.stack(times),parts.sum(2),np.abs(parts[:,1:]-parts[:,:1]).sum(2)


if __name__=='__main__':
    keys=list(product(range(6),('AB','BA'),(-1,1),'AB'))
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=order.build(Path(tmp),driver='forward_odor_panel')
        results=list(pool.map(lambda key:run(exe,key),keys))
    t,counts,changes=map(np.stack,zip(*results))
    with np.load(DEST/'forward_panel.npz') as z:
        np.testing.assert_array_equal(np.asarray(keys),z['keys'])
        np.testing.assert_array_equal(t[:,2],z['times'])
    assert ((t>=0)&(t<=20000)).all()
    v=preference(t).reshape(6,8,3,2).mean(1)
    print('spikes',counts.sum((0,1,2)),'changed',changes.sum((0,1,2)))
    print('means',v.mean(0),'joint',(v>0).all(-1).sum(0))
    print('divergence',(t<20000).sum((0,2,3)))
    for i in (0,1):
        print('same first',((t[:,i]==t[:,2])&(t[:,2]<20000)).sum())
    np.savez_compressed(DEST/'forward_split.npz',keys=keys,times=t,seed=v,counts=counts,changes=changes)
