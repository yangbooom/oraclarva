"""Test whether sensory side and Pre-goro3 side explain training responses."""
from forward_cells import (DEST,np,order,Path,tempfile,ThreadPoolExecutor,product,
                           preference,run)

KEYS=list(product(range(6),('AB','BA'),(-1,1),'AB'))


def sides(ids,cells):
    if len(ids)!=29 or len(set(ids))!=29 or not {234,326}<=set(ids):
        raise ValueError('invalid Pre-goro3 layout')
    flags=np.stack([ids==234,ids==326,~np.isin(ids,(234,326))])
    return np.stack([cells[:,m].sum(1,dtype=np.int64) for m in flags],axis=1)


def exchange(p):
    base=p[:,:1]
    return base.sum(-1)+np.moveaxis(p-base,-1,0)


def activity(key,mirror):
    s,o,k,d=key
    root=DEST/('forward_mirror' if mirror else 'forward_cells')
    rows=[]
    histories=set()
    for a,g in product('AB',('omit','A+','B+')):
        name=f'{s}-{o}-{k}-{g}-{a}-{d}.npz'
        with np.load(root/name) as z:
            ids=z['ids']
            cells=z['cells']
            idx=[ids.tolist().index(i) for i in (234,326)]
            rows.append(cells[:,idx].astype(np.int64))
            if mirror:
                histories.add(str(z['history']))
                with np.load(DEST/name) as ref:
                    assert str(z['graph'])==str(ref['graph'])
    if mirror:
        assert len(histories)==1
    x=np.stack(rows).reshape(2,3,20000,2)
    return np.abs(x[:,1:]-x[:,:1]).sum(2),x.sum(2)


def motor(exe,key):
    return run(exe,key,partitioner=sides,exchange=exchange,groups=3)


def main():
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=order.build(Path(tmp),driver='forward_odor_panel')
        results=list(pool.map(lambda k:motor(exe,k),KEYS))
    t,counts,changes=map(np.stack,zip(*results))
    assert ((t>=0)&(t<=20000)).all()
    with np.load(DEST/'forward_panel.npz') as z:
        np.testing.assert_array_equal(z['keys'],np.asarray(KEYS))
        original=z['times']
    v=preference(t).reshape(6,8,3,2).mean(1)
    print('means',v.mean(0),'joint',(v>0).all(2).sum(0))
    print('diverge',(t<20000).sum((0,2,3)))
    print('same first',((t==original[:,None])&(t<20000)).sum((0,2,3)))
    print('without seed0',v[1:].mean(0))
    for i in range(3):
        print(i,v[:,i])
    np.savez_compressed(DEST/'pregoro_sides.npz',keys=KEYS,times=t,seed=v,counts=counts,changes=changes)


def sensory():
    results=[activity(k,m) for m in (False,True) for k in KEYS]
    changes,counts=map(np.stack,zip(*results))
    changes=changes.reshape(2,6,8,2,2,2)
    counts=counts.reshape(2,6,8,2,3,2)
    delta=changes.mean((2,3,4))
    contrast=delta[...,0]-delta[...,1]
    print('changes',changes.sum((1,2,3,4)),'spikes',counts.sum((1,2,3,4)))
    print('contrast',contrast,'flips',(contrast.prod(0)<0).sum())
    np.savez_compressed(DEST/'pregoro_mirror.npz',keys=KEYS,changes=changes,counts=counts)


if __name__=='__main__':
    import sys
    if '--sensory' in sys.argv:
        sensory()
    else:
        main()
