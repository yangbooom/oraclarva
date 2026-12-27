"""A6 only, driven by stored delivered counts and presynaptic event timelines."""
from collections import Counter
import numpy as np
from numba import njit


@njit
def cell(u):
    out=np.zeros(len(u),np.uint8)
    v=np.zeros(5)
    current=np.zeros(5)
    parts=np.empty((len(u),5))
    qe,qi=np.exp(-.2),np.exp(-.1)
    refractory=0
    for t in range(len(u)):
        current[0]+=u[t,0]*.15
        if t>=600:current[1]+=u[t-600,1]*1.8
        if t:
            current[2]-=u[t-1,2]*4.
            current[3]-=u[t-1,3]*4.
            current[4]+=u[t-1,4]*1.8
        for j in range(5):
            current[j]*=qi if j in (2,3) else qe
            v[j]=0 if refractory else .95*v[j]+5*current[j]
            parts[t,j]=v[j]
        if refractory:refractory-=1
        elif v.sum()>=15:
            out[t]=1
            v[:]=0
            refractory=2
    return out,parts


def main():
    from square_body import OUT
    data=np.load(OUT/'delivered.npy',mmap_mode='r')
    parts=[]
    pairs=Counter()
    totals=Counter()
    windows=Counter()
    block=Counter()
    for g,s,i,m in np.ndindex(2,6,2,2):
        group={}
        for b,h in np.ndindex(2,3):
            name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
            with np.load(OUT/'axial'/name) as z:e=z['events']
            assert not e[:,3].any()
            u=np.column_stack((data[g,s,i,m,b,h,:,3],e[:,[10,43,24,0]]))
            y,p=cell(u)
            np.testing.assert_array_equal(y,e[:,18])
            group[b,h]=(u,y)
            for j in (2,3):
                for lo,hi in ((0,1000),(1000,3000),(3000,11000)):
                    z=p[lo:hi]
                    block[j,lo]+=int(((z.sum(1)-z[:,j]>=15)&(y[lo:hi]==0)).any())
            for t in np.flatnonzero(y):
                parts.append([g,s,h,t,*p[t],u[t,0],u[max(0,t-9):t+1,0].sum()])
            totals.update(dict(zip(['forward','sensor','SEZ','GDL','zero'],u.sum(0))))
        for label,keys in [('odor', [((b,h),(b,2)) for b,h in np.ndindex(2,2)]),
                           ('reciprocal',[((0,h),(1,h)) for h in range(3)])]:
            for k,l in keys:
                a,b=group[k],group[l]
                diff=np.flatnonzero(a[1]!=b[1])
                if not len(diff):continue
                n=diff[0]+1
                drivers=[]
                for j in range(5):
                    if np.array_equal(a[0][:n,j],b[0][:n,j]):continue
                    for origin,target in ((a,b),(b,a)):
                        u=origin[0][:n].copy()
                        u[:,j]=target[0][:n,j]
                        if not np.array_equal(cell(u)[0],target[1][:n]):break
                    else:drivers.append(j)
                pairs[label,g,k[1]==2,n<=1000,tuple(drivers)]+=1
                if drivers==[0]:
                    for width in (1,10,50,100,500):
                        for origin,target in ((a,b),(b,a)):
                            u=origin[0][:n].copy()
                            u[-width:,0]=target[0][max(0,n-width):n,0]
                            if not np.array_equal(cell(u)[0],target[1][:n]):break
                        else: windows[label,k[1]==2,width]+=1
    print('windows',windows,'block',block)
    print(totals,pairs)
    x=np.array(parts)
    for lo,hi in ((0,11000),(0,1000),(1000,3000),(3000,11000)):
        v=x[(x[:,3]>=lo)&(x[:,3]<hi)]
        if not len(v):continue
        w=v[:,4:9]
        print(lo,hi,len(v),'median',np.round(np.median(w,0),3),'needed',((w.sum(1)[:,None]-w)<15).sum(0),
              'same tick forward, prior 10',sum(v[:,9]>0),sum(v[:,10]>0),'suppression >1mV',(w<-1).sum(0))
if __name__=='__main__':
    main()
