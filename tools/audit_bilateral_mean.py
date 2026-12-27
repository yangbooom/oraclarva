"""Read saved omission histories and compare analytic ORN input probabilities only."""
from hashlib import sha256
from itertools import product
import struct
import numpy as np
from audit_movement_exposure import ROOT, concentrations

BASE=ROOT/'data/local'
RUN=BASE/'l1em_public_connectome/runs/control/mujoco_v1'


def histories():
    rows=[]
    for s,o,k,i in product(range(6),('AB','BA'),(-1,1),range(2)):
        folder=BASE/f'research98/seed{s}'
        with (folder/'brain.orn').open('rb') as f:
            assert struct.unpack('<8sI4d',f.read(44))==(b'OLORN001',s,48000.,1.,1.,.05)
        width=float((folder/'body.params').read_text().split()[21])/1000
        path=RUN/('matched_a98','matched_movement98')[i]/f'{s}-{o}-omit-{k}.npz'
        with np.load(path) as z:
            c=concentrations(z['trace'],k,width)
        name=f'{s}-{o}-{k}-omit-{"AB"[i]}-{"AB"[i]}.npz'
        with np.load(RUN/'matched_odor_cross98'/name) as z:
            assert sha256(c.tobytes()).hexdigest()==str(z['history'])
        rows.append(c)
    return np.stack(rows,axis=1)


def main():
    x=histories()
    c=np.concatenate((x,x.mean(-1,keepdims=True)),axis=2)
    a=c[0].copy()
    d=np.empty_like(c)
    b=np.empty_like(c)
    r=np.ones_like(a)
    for t in range(len(c)):
        a+=.001*(c[t]-a)
        d[t]=c[t]-a
        y=np.clip(1+np.minimum(0.,d[t])/.05,0.,1.)
        y[y>.999]=1.
        m=(abs(y-r)>.001)|((y!=r)&((y==0)|(y==1)))
        r[m]=y[m]
        b[t]=r
    print('max drive error',abs(d[:,:,:2].mean(2)-d[:,:,2]).max())
    p=np.clip(d*48000.*.1/1000.,0.,1.)
    for name,v in [('positive',p),('ceiling',p==1),('retention',b),('blocked',b==0)]:
        u=v[:,:,:2].mean(2)
        w=v[:,:,2]
        print(name,u.mean(),w.mean(),abs(w-u).mean(),(w-u>1e-12).mean(),(u-w>1e-12).mean())
        if name=='positive':
            print('per history event delta',((w-u).sum(0)*60).reshape(6,4,2).mean(1))
            print('opposing sign', (d[:,:,0]*d[:,:,1]<0).mean())
            print('expected discordant stimulus events',abs(v[:,:,:2]-w[:,:,None]).sum()/48*30)


if __name__=='__main__':
    main()
