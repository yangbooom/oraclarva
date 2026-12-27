"""Analytic, pre-refractory input charge of archived Step 98 descending events."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'data/local'
RUN=ROOT/'l1em_public_connectome/runs/control/mujoco_v1'
N=20000


def kernels(seed):
    folder=ROOT/f'research98/seed{seed}'
    axial=(folder/'axial').read_text().splitlines()
    bridge=(folder/'axial.bridge').read_text().splitlines()
    cast=(folder/'cast').read_text().splitlines()
    assert axial[1]=='config dt_s 0.001' and axial[3]=='config tau_exc_s 0.005'
    assert bridge[:4]==['2 1.5e-10','18 1.5e-10','43 9e-10','2.0 2.0']
    assert list(map(float,cast[3].split()[:2]))==[0.,4e-10]
    assert list(map(float,cast[4].split()[:5]))==[.5,8e-12,1.,8e-12,0.]
    # An emitted count at t reaches the bridge at t+1. Weights below are pA ms / 1000 (pC).
    n=np.arange(N-1,-1,-1)
    def series(tau):
        return -np.expm1(-n/tau)/-np.expm1(-1/tau)
    excit=np.exp(-1/5)*series(5)
    return np.vstack((n>0,.008*series(500),.9*(excit-.005*series(2000)),.15*excit))


def main():
    kernel=kernels(0)
    for length in (0,1,26,27,1201,1202,N-1):
        m=np.arange(length)
        expected=[int(length>0),.008*np.exp(-m/500).sum(),
                  .9*(np.exp(-(m+1)/5)-.005*np.exp(-m/2000)).sum(),
                  .15*np.exp(-(m+1)/5).sum()]
        np.testing.assert_allclose(kernel[:,N-length-1],expected,atol=1e-12,rtol=0)
    print('first negative SEZ integral after delivery, tick',np.flatnonzero(kernel[2,::-1]<0)[0]-1)
    data={}
    total=[]
    for s in range(6):
        kernel=kernels(s)
        with np.load(RUN/f'naive_cast98/{s}.npz') as z:
            events=z['events']
            keys=z['keys']
        if events.shape!=(20,N,4):
            raise ValueError('incomplete cast records')
        for (slot,g,o,k),e in zip(keys,events,strict=True):
            with np.load(RUN/f'naive_ms98/{s}-{slot}-{g}-{o}-{k}.npz') as z:
                c=z['counts']
                assert z['names'].tolist()==['app','av','forward','MDN','left','right','PDM-DN']
                assert c.shape==(N,7) and np.issubdtype(c.dtype,np.integer) and c.min()>=0
            charge=(kernel*c[:,[6,6,6,2]].T).sum(1)
            total.append(charge)
            data[s,int(slot),g,o,int(k)]=np.r_[charge,e[:,:2].sum(),e[:,2].sum()]
    if len(data)!=120:
        raise ValueError('missing or duplicated trial')
    print('PDM events, gate pC, SEZ pC, forward pC',np.array(total).min(0),np.array(total).max(0))
    for odor in 'AB':
        def net(s,g):
            return np.mean([data[s,i,g,odor,k]-data[s,i,g,'A',0] for i in (1,2) for k in (-1,1)],axis=0)
        x=np.array([net(s,odor+'+')-net(s,('B' if odor=='A' else 'A')+'+') for s in range(6)])
        print(odor,x.round(4),'means',x.mean(0),'positive',(x>0).sum(0),'negative',(x<0).sum(0))
        print('PDM signs same/opposite/tied',[(int((x[:,0]*z>0).sum()),int((x[:,0]*z<0).sum()),int((x[:,0]*z==0).sum())) for z in x[:,1:].T])


if __name__=='__main__':
    main()
