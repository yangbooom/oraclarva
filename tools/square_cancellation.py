"""Audit whether an individually stable response disappears on pooling."""
import numpy as np
from score_square_body import contrast


def contrasts(counts):
    if counts.ndim!=8 or counts.shape[-2]!=6:
        raise ValueError('expected six recall keys')
    x=contrast(counts.reshape(*counts.shape[:6],-1)).reshape(2,6,2,2,6,-1)
    return np.stack([x[0],x[0]-x[1]])


def stable(x):
    # Positive denominators omitted to preserve exact zero contrasts.
    total=x.sum(-2,keepdims=True)
    panels=np.concatenate([total,total-x],axis=-2)
    common=(panels>0).all((0,2,3,4)).sum(0)
    return common,(common>=5)&(panels.sum(1)>0).all((0,1,2,3))


def ratio(x):
    y=x.sum(-2)
    denom=np.abs(y).sum((1,2,3,4))
    if np.any(denom==0):
        raise ValueError('undefined cancellation')
    return np.abs(y.sum(-1)).sum((1,2,3))/denom


def main():
    from square_body import OUT
    with np.load(OUT/'key_cells.npz') as z:
        c=z['counts']
        f=z['forward']
        assert len(np.unique(f))==29
        with np.load(OUT/'keys.npz') as k:
            np.testing.assert_array_equal(c[...,f].mean(-1)/2,k['values'][...,1])
        x=contrasts(c[...,f])
        print('retained',ratio(x))
        for sign in (1,-1):
            common,passed=stable(sign*x)
            print('sign',sign,'hist',np.bincount(common,minlength=7),'pass',passed.sum())
        print('pooled',stable(x.sum(-1,keepdims=True)))
        for group in ('app','av','mbon'):
            y=contrasts(c[...,z[group]])
            print(group,'positive and negative max',stable(y)[0].max(),stable(-y)[0].max())
        for offset in range(6):
            print('leave out',offset,ratio(np.delete(x,offset,axis=1)))


if __name__=='__main__':
    main()
