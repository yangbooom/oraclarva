"""Gross forward and reverse center motion on the same 10 ms grid."""
from event150 import DEST,np,json,extract


def split(nodes):
    p=nodes.astype(float)
    if p.shape!=(12000,13,2) or not np.isfinite(p).all():
        raise ValueError('expected complete planar samples')
    axis=p[:-1,6]-p[:-1,12]
    length=np.linalg.norm(axis,axis=1)
    if (length<=0).any():
        raise ValueError('undefined posterior direction')
    dy=np.diff(p.mean(1),axis=0)
    v=(dy*axis).sum(1)/length
    return np.array([np.maximum(v,0).sum(),np.maximum(-v,0).sum(),v.sum()])


def main():
    rows=[]
    for s in range(6):
        with np.load(DEST/f'{s}.npz') as z,np.load(DEST.parent/f'crawl_v98/seed{s}.npz') as r:
            a=split(r['nodes_um'])
            b=split(extract(z['trace'])[0])
        np.testing.assert_allclose((b-a)[:2]@[1,-1],(b-a)[2],atol=1e-8)
        rows.append([a,b])
    x=np.array(rows)
    delta=x[:,1]-x[:,0]
    print(x.mean(0),delta,(delta<0).all(1).sum())
    (DEST/'motion.json').write_text(json.dumps(x.tolist(),indent=2))


if __name__=='__main__':
    main()
