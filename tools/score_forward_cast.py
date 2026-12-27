"""Check identical pre-divergence sources and score reciprocal gradients."""
from forward_cast_cross import OUT,DEST,np,ORDERS
from score_forward_cross import HISTORY
from forward_heading import measure,positions


def first(mask):
    ticks=np.flatnonzero(mask)
    return int(ticks[0]) if ticks.size else len(mask)


def check(o,k):
    with np.load(OUT/f'{o}-{k}.npz') as z:
        x=z['trace']
    with np.load(DEST/f'{o}-omit-B+-{k}.npz') as z:
        y=z['trace']
    assert x.shape==(20000,107) and np.isfinite(x).all()
    pose=first((x[:,:39]!=y[:,:39]).any(1))
    cast=first((x[:,103:105]!=y[:,103:105]).any(1))
    np.testing.assert_array_equal(x[:cast,:106],y[:cast])
    np.testing.assert_array_equal(x[:pose+1,98:103],y[:pose+1,98:103])
    with np.load(HISTORY/f'0-{o}-omit-{k}.npz') as z:
        e=z['events']
    from score_forward_cross import SOURCE
    with np.load(SOURCE/f'0-{o}-omit-{k}.npz') as z:
        n=first((x[:,:39]!=z['trace'][:,:39]).any(1))+1
    np.testing.assert_array_equal(x[:n,106],e[:n,0,4])
    np.testing.assert_array_equal(x[:n,102],e[:n,1,4])
    print(o,k,'cast/pose',cast,pose,'heading',measure(x[:,:46],k),'events',np.flatnonzero(x[:,45]))
    return k*(positions(x)[-1]-positions(y)[-1])


if __name__=='__main__':
    for o in ORDERS:
        delta=sum(check(o,k) for k in (-1,1))
        print(o,delta.mean(),delta[[0,6,12]])
