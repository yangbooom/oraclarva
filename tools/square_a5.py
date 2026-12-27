"""First-divergence diagnostic for fixed presynaptic histories only."""
import numpy as np
from numba import njit


@njit(cache=True)
def replay(e):
    out=np.zeros(len(e),np.uint8)
    v=-.065
    exc=inh=gate=0.
    refractory=0
    for t in range(len(e)):
        gate*=np.exp(-.001/2.)
        if t>=570 and e[t-570,9]:
            exc+=1.8e-9
        exc*=np.exp(-.2)
        inh*=np.exp(-.1)
        if refractory:
            refractory-=1
            v=-.065
        else:
            v+=.001*((-.065-v)+1e8*(exc-inh-4e-9*gate))/.02
            if v>=-.050:
                out[t]=1
                v=-.065
                refractory=2
        if e[t,3]:
            gate=1.
            inh+=4e-9
        if e[t,23]:
            inh+=4e-9
        if e[t,43]:
            inh+=4e-9
    return out


def transfer(a,b,j,end):
    z=a[:end].copy()
    z[:,j]=b[:end,j]
    return np.array_equal(replay(z),b[:end,17])


def main():
    from square_body import OUT
    from collections import Counter
    result=Counter()
    for g,s,i,b in np.ndindex(2,6,2,4):
        trials=[]
        for h in range(3):
            with np.load(OUT/'axial'/f'{g}-{s}-{i}-{b}-{h}.npz') as z:
                e=z['events']
            np.testing.assert_array_equal(replay(e),e[:,17])
            trials.append(e)
        for a in trials[:2]:
            blank=trials[2]
            hits=np.flatnonzero(a[:,17]!=blank[:,17])
            if not len(hits):
                continue
            end=int(hits[0])+1
            assert end>1000
            drivers=tuple(j for j in (9,3,23,43) if transfer(a,blank,j,end) and
                          transfer(blank,a,j,end))
            result[g,end<=1571,drivers]+=1
    print(result)


if __name__=='__main__':
    main()
