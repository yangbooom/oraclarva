"""Check history, channels and reciprocal signs independently of training order."""
from score_balanced_dynamic import DEST,CACHE,np,aligned


def main():
    base=DEST/'alternate'
    with np.load(DEST/'dynamic.npz') as z:
        ref={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
        original=z['panel']
    with np.load(base/'dynamic.npz') as z:
        p=z['panel']
        app,av=z['app'],z['av']
        index={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    assert len(index)==600
    for key,name in index.items():
        with np.load(base/'dynamic'/(name+'.npz')) as z,np.load(CACHE/(ref[key]+'.npz')) as r:
            for k in ('channels','history'): assert z[k]==r[k]
            x=z['events'].sum(0,dtype=np.int64)
        np.testing.assert_allclose(p[key],[x[7+app].mean()-x[7+av].mean(),*x[[4,3,2,0,1,5,6]]],atol=1e-10)
    v=aligned(p,False)
    for s,m,a in np.ndindex(6,2,2):
        def response(g):
            y=p[s,:,g,a]
            return (y[:,:4].mean(1)-y[:,4]).mean(0)
        raw=response(1+2*m+a)-response(1+2*m+1-a)
        np.testing.assert_allclose(v[s,m,a],raw*(-1 if m else 1),atol=1e-10)
    for d in [aligned(original,False),v]:
        for k in range(3):
            y=d[...,k]*(-1 if k==1 else 1)
            print(k,y.mean(0).round(3).tolist(),(y>0).all(2).sum(0),(y>0).all((1,2)).sum())
        print(d[...,0].reshape(6,4).round(2))


if __name__=='__main__':
    main()
