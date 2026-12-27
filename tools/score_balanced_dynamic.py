"""Score full dynamic histories with matched frozen-network blanks."""
from balanced_dynamic import DEST,CACHE,np
from threshold_paths import NAMES


def aligned(p,own):
    if p.shape!=(6,2,5,2,7,8):
        raise ValueError('incomplete panel')
    y=p[:,:,1:]
    v=y[...,5:,:].mean(-2) if own else y[...,:4,:].mean(-2)
    v=(v-y[...,4,:]).mean(1).reshape(6,2,2,2,8)
    if not np.isfinite(v).all():
        raise ValueError('missing events')
    return (v[:,:,0]-v[:,:,1])*np.array([[1,-1],[-1,1]])[...,None]


def main():
    with np.load(DEST/'dynamic.npz') as z:
        p=z['panel']
        app,av=z['app'],z['av']
        index=z['index']
    keys=set()
    for *key,name in index:
        key=tuple(map(int,key))
        assert key not in keys
        keys.add(key)
        with np.load(CACHE/f'{name}.npz') as z:
            x=z['events'].sum(0)
        expected=[x[7+app].mean()-x[7+av].mean(),*x[[4,3,2,0,1,5,6]]]
        np.testing.assert_allclose(p[key],expected,rtol=0,atol=1e-10)
    assert len(keys)==792
    for own in (False,True):
        d=aligned(p,own)
        for k in range(3):
            y=d[...,k]*(-1 if k==1 else 1)
            print('own' if own else 'shared',NAMES[k],y.mean(0).round(3).tolist(),
                  (y>0).all(2).sum(0),(y>0).all((1,2)).sum())
        print(d[...,0].round(2).reshape(6,4))


if __name__=='__main__':
    main()
