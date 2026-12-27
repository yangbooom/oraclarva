"""Matched posterior progression from t=1 to t=11 on the initial axis."""
import numpy as np
from score_pregoro import trains


def measure(trace):
    if trace.shape != (11000,46) or not np.isfinite(trace).all():
        raise ValueError('incomplete trial')
    rear=trace[[999,2999,10999],:39].reshape(3,13,3)[:,6:,:2]*1e6
    axes=rear[:,0]-rear[:,-1]
    lengths=np.linalg.norm(axes,axis=1)
    if np.any(lengths<=1e-9):
        raise ValueError('undefined posterior axis')
    axes/=lengths[:,None]
    pos=rear.mean(1)@axes[0]
    angle=np.degrees(np.arctan2(abs(axes[0,0]*axes[-1,1]-axes[0,1]*axes[-1,0]),
                               axes[0]@axes[-1]))
    return [pos[2]-pos[0],pos[1]-pos[0],pos[2]-pos[1],len(trains(trace[1000:])),angle]


def contrast(x):
    # timing, circuit, order, reinforcement type, reinforced odor, probe, metric
    if x.shape[:6]!=(2,6,2,2,2,3) or x.ndim!=7 or not np.isfinite(x).all():
        raise ValueError('incomplete panel')
    response=x[...,:2,:]-x[...,2:3,:]
    paired=response[:,:,:,:,0]-response[:,:,:,:,1]
    return paired.mean(2)*np.array([[1,-1],[-1,1]])[...,None]


def main():
    from square_body import OUT
    x=np.empty((2,6,2,2,2,3,5))
    for g,s,i,m,b in np.ndindex(2,6,2,2,2):
        for h in range(3):
            with np.load(OUT/f'{g}-{s}-{i}-{2*m+b}-{h}.npz') as z:
                key=(str(z['graph']),str(z['prefix']))
                if h==0:
                    ref=key
                assert key==ref
                x[g,s,i,m,b,h]=measure(z['trace'])
    np.testing.assert_allclose(x[...,0],x[...,1]+x[...,2],atol=1e-9)
    paired,gap=contrast(x)
    both=np.ones(6,bool)
    for name,y in [('paired',paired),('adjusted',paired-gap)]:
        passed=(y[...,0]>0).all((1,2))
        both &= passed
        print(name,'joint',passed.sum(),'mean',y.mean(0).round(3).tolist())
        print(y[...,0].reshape(6,4).round(2))
    print('intersection',both.sum())
    np.save(OUT/'metrics.npy',x)


if __name__=='__main__':
    main()
