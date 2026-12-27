"""Decompose panel differences before summing over time and trajectory source."""
from j1_relays import DEST,OUT,ORDERS,PAIRS,np,json


def summarize(v):
    if v.shape!=(6,2,20) or not np.isfinite(v).all():
        raise ValueError('expected six seeds, two path sources and twenty seconds')
    total=v.sum(2)
    gross=np.abs(v).sum(2)
    neg=(v<0).all(1).sum(0)
    pos=(v>0).all(1).sum(0)
    return dict(mean=float(total.mean()),seeds=total.mean(1).tolist(),
                negative=int((total<0).all(1).sum()),positive=int((total>0).all(1).sum()),
                negative_bins=(np.flatnonzero(neg>=5)+1).tolist(),
                positive_bins=(np.flatnonzero(pos>=5)+1).tolist(),
                zero=int((gross==0).sum()),opposing=int((gross>np.abs(total)).sum()),
                cancellation=float(1-np.abs(total).sum()/gross.sum()) if gross.sum() else None)


def score(relays=True):
    names=['j1','PDM']+(['n1','f1','BI','BH','emitted_PDM'] if relays else [])
    records=json.loads((OUT/'panel/report.json').read_text())
    x=np.zeros((6,2,2,2,2,2,20,len(names)))
    for s,j,e,i,k,r in np.ndindex(x.shape[:-2]):
        tag=f'{s}-{ORDERS[j]}-{e}-{"AB"[i]}-{2*k-1}-{r}'
        with np.load(OUT/'panel'/f'{tag}.npz') as z:
            a=z['events']
        for name,col in [('j1',[7,8]),('pdm',[4])]:
            t=np.flatnonzero((a[:,0,col]!=a[:,1,col]).any(1))
            assert records[tag][name]==(int(t[0]) if len(t) else None)
        b=[a[:,:,7:9].sum(2),a[:,:,4]]
        if relays:
            with np.load(DEST/f'{tag}.npz') as z:
                np.testing.assert_array_equal(z['ids'],PAIRS)
                y=z['events'].astype(np.int64).reshape(20000,2,5,2).sum(3)
            np.testing.assert_array_equal(y[:-1,:,4],a[1:,:,4])
            b.extend(y.transpose(2,0,1))
        m=np.stack(b,axis=2)
        x[s,j,e,i,k,r]=(m[:,0]-m[:,1]).reshape(20,1000,-1).sum(1)
    v=(x[:,:,:,0]-x[:,:,:,1]).mean((1,2,3))
    result={name:summarize(v[...,idx]) for idx,name in enumerate(names)}
    for name,d in result.items():
        print(name,d)
    if relays:
        np.savez_compressed(DEST/'bins.npz',counts=x,names=names)
        (DEST/'summary.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    score()
