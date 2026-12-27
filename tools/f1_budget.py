"""Compare transmitted and arrived drive with membrane voltage and firing."""
from square_body import OUT,DEST,ix,np
from square_cancellation import contrasts,stable


def parts(counts,weights):
    mean=weights.mean(0)
    by_weight=counts@(weights-mean)
    by_activity=counts@mean
    np.testing.assert_allclose(by_weight+by_activity,counts@weights,atol=1e-9)
    return by_weight,by_activity


def main():
    c=np.load(OUT/'key_cells.npz')['counts']
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    cells=[468,1880]
    local=[list(st['mbon']).index(j) for j in cells]
    budgets=np.empty((*c.shape[:-1],2,3))
    for s in range(6):
        other=ctx.network(s).weights[:,cells].toarray()
        other[st['kc']]=0
        for g in range(2):
            weights=np.load(DEST/(('gap-' if g else '')+f'{s}.npz'))['weights']
            for i,m in np.ndindex(2,2):
                key=g,s,i,m
                w=weights[i,1+2*m:3+2*m][...,local]
                n=c[key].reshape(2,-1,c.shape[-1])
                weight,activity=parts(n[...,st['kc']],w)
                budgets[key]=np.stack([weight,activity,n@other],axis=-1).reshape(2,3,6,2,3)
    full=contrasts(budgets.sum(-1))
    with np.load(OUT/'n1_input.npz') as z:
        ix2=[list(z['via']).index(j) for j in cells]
        np.testing.assert_allclose(full.mean(-2),z['components'].sum(-1)[...,ix2],atol=1e-9)
    np.save(OUT/'f1_budget.npy',budgets)
    for name,a in zip(('weight','activity','other','full'),
                      [*[contrasts(budgets[...,j]) for j in range(3)],full]):
        print(name,stable(a)[0],abs(a.mean(-2)).sum((1,2,3)).round(2))
    v=np.load(OUT/'f1_voltage.npy')
    for j in (0,2,3,4):
        x=contrasts(v[...,j])
        if j==2: x/=20000
        print(j,stable(x)[0],x.mean((1,4))[1].round(5).tolist())


if __name__=='__main__':
    main()
