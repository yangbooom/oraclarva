"""Audit first joint threshold crossings, with censoring and matched coverage."""
from audit_bilateral_mean import histories, np


def main():
    c=histories()
    a=c[0].copy()
    hit=np.zeros(c.shape[:2],dtype=bool)
    for t,x in enumerate(c):
        a+=.001*(x-a)
        hit[t]=np.all((x-a)*48000.>=150.,axis=1)
    t=np.where(hit.any(0),hit.argmax(0),-1)
    complete=(t>=0)&(t+2000<=len(hit))
    valid=np.flatnonzero(complete)
    durations=np.array([hit[t[j]:t[j]+2000,j].sum() for j in valid])
    print('onsets, complete, sustained',sum(t>=0),len(valid),sum(durations==2000))
    print('onset min,Q1,median,Q3,max',np.percentile(t[valid],[0,25,50,75,100]))
    print('above ms',np.percentile(durations,[0,25,50,75,100]))
    print("shorter than 2 s",[(np.unravel_index(j,(6,2,2,2)),int(t[j]),int(n)) for j,n in zip(valid,durations) if n<2000])
    x=t.reshape(6,2,2,2)
    print('within seed: AB -A -B +A +B BA -A -B +A +B')
    print(x.reshape(6,-1))
    for axis,name in enumerate(('seed','order','gradient','odor')):
        v=np.moveaxis(x,axis,0).reshape(x.shape[axis],-1)
        print(name,[(int((r>=0).sum()),float(np.median(r[r>=0])) if (r>=0).any() else None) for r in v])
        if axis:
            both=(v>=0).all(0)
            delta=v[1,both]-v[0,both]
            print('both,first only,second only,neither',both.sum(),sum((v[0]>=0)&(v[1]<0)),sum((v[0]<0)&(v[1]>=0)),(v<0).all(0).sum(),'median ms delta',np.median(delta))
    print('complete seed-order quartets',complete.reshape(6,2,4).all(2).sum())
    print('unique histories',len({v.tobytes() for v in c.transpose(1,0,2)[valid]}))


if __name__=='__main__':
    main()
