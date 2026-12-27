"""All direct two-edge paths between n1 and the predefined descending groups."""
from square_body import OUT,ix,np
from square_cancellation import contrasts,stable


def audit(panels,ids):
    flags=[]
    for panel in panels:
        y=contrasts(panel[...,ids])
        pair=[stable(d*y) for d in (1,-1)]
        flags.append(np.stack([r[1] for r in pair]))
        print('max common', [r[0].max() for r in pair],
              'passing', [ids[r[1]].tolist() for r in pair])
    return np.logical_and.reduce(flags[:3])


def main():
    with np.load(OUT/'key_cells.npz') as z:
        original=z['counts']
        skids=z['ids'].astype(str)
    with np.load(OUT/'n1_sign.npz') as z:
        data=z['counts']
        rows=z['rows']
        groups=[z['forward'],z['pdm']]
    _,ctx,_=ix.base.d.load_reference()
    net=ctx.network(0)
    np.testing.assert_array_equal(skids,np.asarray(net.skids).astype(str))
    w=net.weights
    direct=np.unique(w[rows].nonzero()[1])
    for targets in groups:
        via=np.intersect1d(direct,w[:,targets].nonzero()[0])
        via=np.setdiff1d(via,np.r_[rows,targets])
        print('targets',len(targets),'direct',w[rows][:,targets].nnz,'relays',len(via))
        if len(via):
            robust=audit([original,*data],via)
            print('robust',via[robust.any(0)])
    print('all n1 direct outputs',len(direct))
    audit([original,*data],direct)


if __name__=='__main__':
    main()
