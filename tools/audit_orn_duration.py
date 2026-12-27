"""Duration and expected stimulus counts on frozen bilateral concentration traces."""
from audit_bilateral_mean import histories, np


def runs(mask):
    edge=np.diff(np.r_[False,mask,False].astype(int))
    return np.flatnonzero(edge<0)-np.flatnonzero(edge>0)


def main():
    c=histories()
    a=c[0].copy()
    hz=np.empty_like(c)
    for i,row in enumerate(c):
        a+=.001*(row-a)
        hz[i]=10000*np.clip((row-a)*48000*.1/1000,0,1)
    assert hz.shape==(20000,48,2)
    for h in (75,150):
        for kind,x in [('one side',hz.reshape(20000,96)),('both',hz.min(2))]:
            dur=[runs(row>=h) for row in x.T]
            u=np.concatenate(dur)
            peak=np.array([v.max(initial=0) for v in dur])
            print(h,kind,len(u),'p25/50/75/max',np.percentile(u,[25,50,75,100]),
                  'ever,1s,2s,truncated',sum(peak>0),sum(peak>=1000),sum(peak>=2000),sum(x[-1]>=h))
        starts=[(i,np.flatnonzero(row>=h)[0]) for i,row in enumerate(hz.min(2).T) if (row>=h).any()]
        for span in (1000,2000):
            mass=[hz[t:t+span,i].sum()*.003 for i,t in starts if t+span<=len(hz)]
            print(h,span,"first bilateral crossing n, median expected",len(mass),np.median(mass))
        near=((hz>=.8*h)&(hz<=1.2*h)).all(2)
        print('both near +/-20% max ms',max(runs(row).max(initial=0) for row in near.T))
    print('both 75-150 max ms',max(runs(row).max(initial=0) for row in ((hz>=75)&(hz<=150)).all(2).T))
    print('first 1-3 s total',np.percentile(hz[1000:3000].sum((0,2))*.003,[0,50,100]))
    print('20s total',np.percentile(hz.sum((0,2))*.003,[0,25,50,75,100]))
    print('20s by seed',hz.sum((0,2)).reshape(6,8).mean(1)*.003)
    print('input mass >150',hz[hz>150].sum()/hz.sum())


if __name__=='__main__':
    main()
