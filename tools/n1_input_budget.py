"""Signed recurrent impulse budget emitted toward direct n1 relay neurons."""
from square_body import OUT,DEST,ix,np
from square_cancellation import contrasts


def main():
    with np.load(OUT/'key_cells.npz') as z:
        c=z['counts']
        f=z['forward']
        ids=z['ids'].astype(str)
    rows=np.load(OUT/'n1_sign.npz')['rows']
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    w=ctx.network(0).weights
    via=np.intersect1d(w[rows].nonzero()[1],w[:,f].nonzero()[0])
    via=np.setdiff1d(via,np.r_[rows,f])
    assert len(via)==20
    out=np.zeros((*c.shape[:-1],len(via),2))
    for s in range(6):
        net=ctx.network(s)
        np.testing.assert_array_equal(ids,np.asarray(net.skids).astype(str))
        for g in range(2):
            weights=np.load(DEST/(('gap-' if g else '')+f'{s}.npz'))['weights']
            for i,m,b in np.ndindex(2,2,2):
                key=g,s,i,m,b
                mat=net.weights[:,via].toarray()
                for col,cell in enumerate(via):
                    jj=np.flatnonzero(st['mbon']==cell)
                    if len(jj):
                        mat[st['kc'],col]=weights[i,1+2*m+b,:,jj[0]]
                full=c[key]@mat
                part=c[key][...,rows]@mat[rows]
                mat[rows]=0
                other=c[key]@mat
                np.testing.assert_allclose(full,part+other,atol=1e-9)
                out[key]=np.stack([part,other],axis=-1)
    y=contrasts(out.reshape(*c.shape[:-1],-1)).mean(-2).reshape(2,6,2,2,len(via),2)
    direct=np.abs(y[...,0]).sum((1,2,3))
    total=np.abs(y.sum(-1)).sum((1,2,3))
    assert np.all(direct>0)
    ratio=total/direct
    print('min/median/max',np.percentile(ratio,[0,50,100],axis=1))
    print('below half', (ratio<=.5).sum(1),(ratio<=.5).all(0).sum())
    print('above 1', (ratio>1).sum(1))
    np.savez_compressed(OUT/'n1_input.npz',via=via,components=y)


if __name__=='__main__':
    main()
