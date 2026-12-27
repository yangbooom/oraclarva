"""Within-history decomposition on crossed KC weights and positive odor draws."""
from balanced_valence import np,DEST


def effects(x):
    if x.shape[-2:]!=(6,6) or not np.isfinite(x).all():
        raise ValueError('incomplete weight by draw panel')
    z=x-x.mean((-2,-1),keepdims=True)
    w=z.mean(-1,keepdims=True)
    k=z.mean(-2,keepdims=True)
    terms=np.stack([(a*a).mean((-2,-1)) for a in (w,k,z-w-k)],-1)
    np.testing.assert_allclose(terms.sum(-1),x.var((-2,-1)),atol=1e-10)
    return terms


def main():
    with np.load(DEST/'cross.npz') as z:
        x=z['panel']
        app,av=z['app'],z['av']
        events=z['events']
    assert (events==events[:,:,:,:1,:1]).all()
    v=x[...,:6,:]-x[...,6:,:]
    d=v[:,:,:,0]-v[:,:,:,1]
    value=d[...,5+app].mean(-1)-d[...,5+av].mean(-1)
    with np.load(DEST/'onset.npz') as z:
        terms=z['terms'][:5]
    for s in range(5):
        np.testing.assert_allclose(value[s,...,s,s],terms[s,:,1,0,:,0,0]-terms[s,:,2,0,:,0,0],atol=1e-10)
    for name,a in [('value',value),('PDM',-d[...,4]),('forward',d[...,3])]:
        m=effects(a).mean((1,2))
        print(name,'variance',m.round(3),'weight wins',(m[:,0]>m[:,1]).sum())
        avg=a.mean((1,2))
        print('positive across 36', (avg>0).sum((1,2)))
        if name=='value':
            print('weight means',avg.mean(2).round(2))
            print('native weights, each key',np.stack([avg[s,s] for s in range(5)]).round(2))
    np.savez_compressed(DEST/'cross_score.npz',value=value,effects=effects(value),counts=d)


if __name__=='__main__':
    main()
