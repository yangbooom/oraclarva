"""Paired geometry with versus without the early A6 event, stored 1 ms rows."""
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
t=2176


def read(order,arm,donor,k):
    path=(root/'matched_movement98'/f'0-{order}-{arm}-{k}.npz' if arm==donor else
          root/'forward_cross98'/f'{order}-{arm}-{donor}-{k}.npz')
    with np.load(path) as z:
        x=z['trace'][:4410]
    assert bool(x[t,44])==(donor=='omit' and k==-1)
    return x[:,:39].reshape(-1,13,3)*1e6


def first(b):
    ix=np.flatnonzero(b)
    return int(ix[0]+t) if ix.size else None


for k in (-1,1):
    for arm in ('omit','B+'):
        for order in ('AB','BA'):
            a,b=[read(order,arm,d,k) for d in ('omit','B+')]
            delta=a-b
            print(k,arm,order,'first',np.flatnonzero((delta!=0).any(axis=(1,2)))[:1])
            if k==1:
                continue
            lengths=[np.linalg.norm(np.diff(p,axis=1),axis=2) for p in (a,b)]
            short=lengths[1]-lengths[0]
            print('extra short >1',[(j,first(short[t:,j]>=1)) for j in range(7,12)])
            for l in lengths:
                z=l[:,9]
                print('A6',z[t-1],z[t]-z[t-1],first(z[t:]<=z[t-1]-1),z[t:4409].min(),z[t:4409].argmin()+t)
            print('pad xy1', [first(np.linalg.norm(d,axis=1)>=1) for d in delta[t:,:,:2].transpose(1,0,2)])
            for u in (2276,2676,3220,3801,4408):
                print(u,round(short[u,9],2),delta[u,:,1].round(1),round(delta[u,:,1].mean(),2))

for donor in ('omit','B+'):
    p=read('AB','omit',donor,-1)
    for arm in ('B+','omit'):
        for order in ('AB','BA'):
            np.testing.assert_array_equal(read(order,arm,donor,-1),p)
            np.testing.assert_array_equal(read(order,arm,'omit',1),read(order,arm,'B+',1))
    for j in (9,10,11):
        z=np.linalg.norm(p[:,j]-p[:,j+1],axis=1)
        print(donor,j,'lengths',z[[2175,2228,2301,2543,2929,3801,4408]].round(2),
              'last peak before 2176',np.flatnonzero(np.diff(z[:2177])>=0)[-1]+1,
              'late peak',z[t:3000].argmax()+t,'min',z[t:4409].argmin()+t)
