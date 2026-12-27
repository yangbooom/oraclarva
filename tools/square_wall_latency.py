"""First sensor spike versus mechanical shortening after isolated A6 output."""
from score_square_wall import np,sensor


def latency(e,w,length):
    spikes=np.flatnonzero(e[:,18])
    variants=[]
    for cols in ([1,3],[0,2]):
        z=w.copy()
        z[:,cols]=0
        variants.append(sensor(z,z[:,4]))
    rows=[]
    for j,t in enumerate(spikes):
        if t<1000 or t+3000>len(e) or (j and t-spikes[j-1]<2000):
            continue
        if j+1<len(spikes) and spikes[j+1]-t<3000:
            continue
        first=[]
        for v in [e[:,9],*variants]:
            idx=np.flatnonzero(v[t:t+3000])
            first.append(int(idx[0]) if len(idx) else -1)
        drop=length[t-1]-length[t-1:t+3000]
        hits=np.flatnonzero(drop>=1)
        tick=t+first[0]
        opened=np.flatnonzero(w[t:t+3000,4]>0)
        gate_delay=int(opened[0]) if len(opened) else -1
        rows.append([*first,int(hits[0]) if len(hits) else -1,
                     drop[first[0]] if first[0]>=0 else np.nan,gate_delay,
                     float(length[tick-2]-length[tick-1]) if first[0]>=0 else np.nan,
                     int((w[tick,[1,3]]>0).all()) if first[0]>=0 else -1])
    return rows


def main():
    from square_body import OUT
    rows=[]
    for g,s,i,b,h in np.ndindex(2,6,2,4,3):
        name=f'{g}-{s}-{i}-{b}-{h}.npz'
        with np.load(OUT/name) as z:
            xyz=z['trace'][:,:39].reshape(-1,13,3)
        length=np.linalg.norm(xyz[:,9]-xyz[:,10],axis=1)*1e6
        with np.load(OUT/'wall'/name) as z,np.load(OUT/'axial'/name) as r:
            for row in latency(r['events'],z['wall'],length):
                rows.append([g,s,h,*row])
    a=np.array(rows)
    assert len(a)==196
    for g in range(2):
        for blank in [False,True]:
            x=a[(a[:,0]==g)&((a[:,2]==2)==blank),3:]
            y=x[x[:,0]>=0]
            print(g,blank,len(x),len(y),'after 1um',((y[:,3]>=0)&(y[:,0]>=y[:,3])).sum(),
                  'same strain/speed', (y[:,1:3]==y[:,:1]).sum(0),
                  'median delay,drop',np.median(y[:,[0,4]],0))
    v=a[a[:,3]>=0]
    print('same gate tick, within 5, center decreasing, both walls decreasing',
          (v[:,3]==v[:,8]).sum(),((v[:,8]>=0)&(v[:,3]-v[:,8]<=5)).sum(),
          (v[:,9]>0).sum(),v[:,10].sum())
    print('center change um',np.percentile(v[:,9],[0,25,50,75,100]))
    np.save(OUT/'latency.npy',a)


if __name__=='__main__':
    main()
