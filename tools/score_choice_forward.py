"""Distinguish the signed readout from cell and tick resolved contrasts."""
from choice_forward import OUT,DEST,np


def decompose(x):
    if x.shape[:3]!=(2,2,2) or x.ndim!=5 or x.shape[-1]!=34:
        raise ValueError('incomplete cross')
    np.testing.assert_array_equal(x[...,3],x[...,5:].sum(-1))
    z=x.astype(np.int64)
    d=z[:,:,0]-z[:,:,1]
    a,b=d[0]-d[1]
    return np.stack((a+b,a-b))*.5


def metrics(v):
    total=v.sum(1)
    np.testing.assert_array_equal(total[:,3],total[:,5:].sum(-1))
    return np.column_stack((abs(total[:,3]),abs(total[:,5:]).sum(-1),
                            abs(v[:,:,3]).sum(1),abs(v[:,:,5:]).sum((1,2)),
                            abs(total[:,4])))


def hidden(events):
    c=events[0,:,5:]!=events[1,:,5:]
    diff=c.any(1)
    visible=events[0,:,3]!=events[1,:,3]
    assert not (visible&~diff).any()
    return [diff.sum(),(diff&~visible).sum(),int(diff.any() and not visible[diff.argmax()])]


def main():
    rows=np.load(DEST/'axial_prefix.npy')
    results=[]
    layout=None
    for row in rows:
        with np.load(OUT/('-'.join(map(str,row[:6]))+'.npz')) as z:
            np.testing.assert_array_equal(row,z['row'])
            if layout is None: layout=z['cells']
            np.testing.assert_array_equal(layout,z['cells'])
            x=z['events']
            assert x.shape[3]==row[7]-int(z['cut'])+1
            v=decompose(x)
            results.append((metrics(v),hidden(x[row[3],row[4]]),v.sum(1)))
    m,h,d=map(np.stack,zip(*results))
    for arm in range(2):
        use=rows[:,0]==arm
        per=np.stack([m[use&(rows[:,1]==s)].mean(0) for s in range(5)])
        assert np.isfinite(per).all()
        print(arm,'common/specific',per.mean(0).round(2),'wins',(per[:,1]>per[:,0]).sum(0),
              'hidden',h[use].sum(0),'by seed',per[:,:,0].round(2))
    np.savez_compressed(OUT/'summary.npz',rows=rows,metrics=m,hidden=h,signed=d,cells=layout)


if __name__=='__main__':
    main()
