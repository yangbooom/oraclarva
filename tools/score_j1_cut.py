"""Compare fixed-trajectory A+ vs j1 restoration with or without three output groups."""
from j1_relays import OUT,DEST,PAIRS,np


def count(x):
    assert x.shape==(20000,2,19)
    d=x[:,0].astype(np.int64)-x[:,1].astype(np.int64)
    y=d.sum(0)
    return [y[7:9].sum(),*y[9:17].reshape(4,2).sum(1),y[4],y[5:7].sum()]


def main(order='AB'):
    rows=np.empty((6,2,2,2,7))
    for s,i,k in np.ndindex(6,2,2):
        tag=f'{s}-{order}-0-{"AB"[i]}-{2*k-1}-0.npz'
        with np.load(OUT/'panel'/tag) as a,np.load(DEST/tag) as b,np.load(DEST/'cut'/tag) as c:
            np.testing.assert_array_equal(c['ids'],PAIRS)
            rows[s,i,k,0]=count(np.concatenate((a['events'],b['events']),axis=2))
            rows[s,i,k,1]=count(c['events'])
    v=(rows[:,0]-rows[:,1]).mean(1)
    for j,name in enumerate(('j1','n1','f1','BI','BH','PDM','cast')):
        a,b=v[:,:,j].T
        print(name,a,b,'reduced',sum(abs(b)<abs(a)),'same nonzero sign',sum(a*b>0))


if __name__=='__main__':
    import sys
    main('BA' if '--ba' in sys.argv else 'AB')
