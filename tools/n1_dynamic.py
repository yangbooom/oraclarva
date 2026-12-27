"""Test transfer of an exploratory square-pulse signal to archived dynamic inputs."""
from score_balanced_dynamic import DEST,np,aligned
from square_body import OUT


def load(folder):
    with np.load(OUT/'key_cells.npz') as z:
        skids=z['ids'][z['mbon']].astype(str).tolist()
    left,right=[7+skids.index(k) for k in ('15398730','6703240')]
    with np.load(folder.with_suffix('.npz')) as z:
        p=z['panel'].copy()
        app,av=z['app'],z['av']
        rows=z['index']
    panel=np.full_like(p,np.nan)
    histories={}
    for *idx,name in rows:
        key=tuple(map(int,idx))
        assert key not in histories
        with np.load(folder/f'{name}.npz') as z:
            x=z['events'].sum(0,dtype=np.int64)
            histories[key]=(str(z['history']),str(z['channels']))
        np.testing.assert_allclose(p[key][0],x[7+app].mean()-x[7+av].mean(),atol=1e-10)
        panel[key]=[x[left],x[right],x[left]+x[right],*p[key][:5]]
    return panel,histories


def main():
    p,ref=load(DEST/'dynamic')
    q,alt=load(DEST/'dynamic_gap')
    assert len(ref)==792 and len(alt)==600
    assert all(ref[k]==v for k,v in alt.items())
    results=[aligned(p,False),aligned(p,False)-aligned(q,False),aligned(p,True)]
    for j in range(3):
        common=np.ones(6,bool)
        for d in results:
            y=d[...,j]
            ok=(y>0).all((1,2))
            common &= ok
            print(j,ok.astype(int),y.mean(0).round(2).tolist())
        print('common',common.sum())
    np.save(OUT/'n1_dynamic.npy',results)


if __name__=='__main__':
    main()
