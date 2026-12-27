"""Compare paired training to an identical reinforcement train delivered in the gap."""
from balanced_dynamic import DEST,CACHE,np
from score_balanced_dynamic import aligned


def compare(paired,gap):
    return aligned(paired,False)-aligned(gap,False)


def main():
    with np.load(DEST/'onset.npz') as z:
        onset=z['onset']
        early=z['aligned'][...,0,:]
    with np.load(DEST/'dynamic.npz') as z:
        original=z['panel']
        ref={tuple(map(int,row[:-1])):row[-1] for row in z['index']}
        app,av=z['app'],z['av']
    cache=DEST/'dynamic_gap'
    with np.load(cache.with_suffix('.npz')) as z:
        gap=z['panel']
        index={tuple(map(int,row[:-1])):row[-1] for row in z['index']}
        np.testing.assert_array_equal(app,z['app'])
        np.testing.assert_array_equal(av,z['av'])
    assert len(index)==600
    tpanel=np.zeros_like(gap)
    for key,name in index.items():
        s,i,g,a,h=key
        with np.load(cache/(name+'.npz')) as u,np.load(CACHE/(ref[key]+'.npz')) as v:
            for k in ('history','channels'): assert u[k]==v[k]
            x=u['events']
            if g==0:
                np.testing.assert_array_equal(x,v['events'])
                assert u['graph']==v['graph']
        if h==4: continue
        with np.load(cache/(index[s,i,g,a,4]+'.npz')) as z:
            blank=z['events']
        t=onset[s,i,h]
        np.testing.assert_array_equal(x[:t],blank[:t])
        delta=x.astype(np.int64)-blank
        def read(v):
            y=v.sum(0)
            return [y[7+app].mean()-y[7+av].mean(),*y[[4,3,2,0,1,5,6]]]
        np.testing.assert_allclose(read(delta),gap[key]-gap[s,i,g,a,4],atol=1e-10)
        tpanel[key]=read(delta[t:t+2000])
    result=compare(original,gap)
    first=early-aligned(tpanel,False)[...,:3]
    for name,d in [('full',result),('first',first)]:
        print(name,d[...,0].reshape(6,4).round(3))
        for k in range(3):
            y=d[...,k]*(-1 if k==1 else 1)
            print(k,y.mean(0).round(3).tolist(),(y>0).all(2).sum(0),(y>0).all((1,2)).sum())
    np.savez_compressed(DEST/'gap_score.npz',full=result,first=first)


if __name__=='__main__':
    main()
