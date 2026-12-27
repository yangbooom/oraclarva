"""Score paired frozen replays using integer contrasts before normalization."""
from matched_replay import DEST,SOURCE,ORDERS,GROUPS,graph_for,ix,json,np,concentrations

KEYS=('valence','pdm','steer','drive','mdn','cast','cast_side')


def contrast(events):
    if events.shape!=(20000,2,9) or events.dtype!=np.int64 or events.min()<0 or events[:,:,5:7].max()>1:
        raise ValueError('invalid paired replay')
    if events[0,:,:5].any():
        raise ValueError('descending signals must have a one-tick delay')
    return (events[:,0]-events[:,1]).sum(0)


def counts(diff,k):
    left,right,mdn,drive,pdm,cl,cr,app,av=diff
    return np.array([3*app-4*av,pdm,k*(left-right),drive,mdn,cl+cr,k*(cl-cr)])


def panel(y):
    if y.shape!=(6,2,2,2,7) or not np.isfinite(y).all():
        raise ValueError('expected six complete paired seeds')
    v=y.sum((1,2,3))
    joint=(v[:,0]>0)&(v[:,1]<0)
    rates=v/(8*20*np.array([48,1,1,1,1,1,1]))
    return dict(n=int(joint.sum()),supported=bool(joint.sum()>=5 and v[:,0].sum()>0 and v[:,1].sum()<0),
                rates={key:col.tolist() for key,col in zip(KEYS,rates.T,strict=True)})


def read(s,o,a,k):
    with np.load(DEST/f'{s}-{o}-{a}-{k}.npz') as z:
        assert z['sizes'].tolist()==[16,12]
        assert z['graphs'].tolist()==[ix.base.digest(graph_for(s,o,g)) for g in GROUPS]
        x=z['events']
        c=z['concentration']
    if k:
        with np.load(SOURCE/f'{s}-{o}-{a}-{k}.npz') as z:
            t=z['trace']
        width=float((ix.base.ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
        np.testing.assert_array_equal(c,concentrations(t,k,width))
        np.testing.assert_array_equal(x[:,GROUPS.index(a),5:7].any(1),t[:,45])
    else:
        np.testing.assert_array_equal(c,np.full((20000,2),.5))
    return x


def main():
    y=np.zeros((6,2,2,2,7),dtype=np.int64)
    raw=np.zeros_like(y)
    times=[]
    for s in range(6):
        for i,o in enumerate(ORDERS):
            blank=read(s,o,'blank',0)
            control=contrast(blank)
            for j,a in enumerate(GROUPS):
                for h,k in enumerate((-1,1)):
                    x=read(s,o,a,k)
                    d=contrast(x)
                    y[s,i,j,h]=counts(d-control,k)
                    raw[s,i,j,h]=counts(d,k)
                    change=(x[:,0]-x[:,1])-(blank[:,0]-blank[:,1])
                    def first(cols):
                        hits=np.flatnonzero(change[:,cols].any(axis=1))
                        return int(hits[0]) if hits.size else None
                    times.append(dict(seed=s,order=o,source=a,sign=k,mbon=first([7,8]),
                                      pdm=first([4]),steer=first([0,1]),cast=first([5,6])))
    out=dict(net=panel(y),raw=panel(raw),counts=y.tolist(),timing=times)
    for label in ('net','raw'):
        print(label,out[label]['n'],out[label]['supported'])
        for key,v in out[label]['rates'].items():
            print(key,round(np.mean(v),5),np.round(v,4))
    print('changed histories', {k:sum(t[k] is not None for t in times) for k in ('mbon','pdm','steer','cast')})
    (DEST/'verified.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
