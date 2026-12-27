"""Reconstruct sensor 9 and isolate the two reconstructed input factors."""
from square_reciprocal_a5 import np, drivers, replay, Counter
from numba import njit


@njit(cache=True)
def sensor(w,gate):
    out=np.zeros(len(w),np.uint8)
    v=-.065
    refractory=0
    adaptation=0.
    for t in range(len(w)):
        adaptation*=np.exp(-.001/4.)
        both=min(1.,w[t,0]+w[t,1],w[t,2]+w[t,3])
        current=max(0.,both*gate[t]*4e-9-adaptation)
        if refractory:
            refractory-=1
            v=-.065
        else:
            v+=.001*((-.065-v)+1e8*current)/.02
            if v>=-.05:
                v=-.065
                refractory=2
                out[t]=1
                adaptation=max(adaptation,4e-9*3.35)
    return out


def verify(e,w):
    assert (w[:,6]==1).all()
    both=np.minimum(1.,np.minimum(w[:,0]+w[:,1],w[:,2]+w[:,3]))
    np.testing.assert_allclose(np.maximum(0.,both*w[:,4]*4e-9-w[:,5]),w[:,7],
                               atol=1e-22,rtol=1e-13)
    np.testing.assert_array_equal(sensor(w,w[:,4]),e[:,9])


def swap(x,y,end,k):
    a,w=x
    b,u=y
    z=a[:end].copy()
    z[:,9]=sensor(u[:end] if k==0 else w[:end],(w if k==0 else u)[:end,4])
    return np.array_equal(replay(z),b[:end,17])


def main():
    from square_body import OUT,ix
    counts=Counter()
    activity=Counter()
    for g,s,i,m,h in np.ndindex(2,6,2,2,3):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        config=(base/'axial.feedback').read_text().split()
        assert list(map(float,config[-5:-1]))==[1000.,4e-9,4.,3.35]
        pair=[]
        for b in range(2):
            name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
            with np.load(OUT/'wall'/name) as z,np.load(OUT/'axial'/name) as r:
                w,e=z['wall'],r['events']
            verify(e,w)
            pair.append((e,w))
            hit=e[:,9].astype(bool)
            activity['spikes']+=int(hit.sum())
            activity['gate saturated']+=int((w[hit,4]==1).sum())
            activity['strain alone saturated']+=int((w[hit][:,[0,2]]>=1).all(1).sum())
            activity['speed alone saturated']+=int((w[hit][:,[1,3]]>=1).all(1).sum())
        a,b=pair
        label,t=drivers(a[0],b[0])
        if label!='(9,)':
            continue
        which=tuple(k for k in range(2) if swap(a,b,t+1,k) and swap(b,a,t+1,k))
        counts[g,'blank' if h==2 else 'odor',which]+=1
    print(counts,activity)


if __name__=='__main__':
    main()
