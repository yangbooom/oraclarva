"""Inspect archived gate opening and all sensory events, without neural replay."""
from square_body import OUT,np
from collections import Counter

def main():
    rows=[]
    events=[]
    firsts=[]
    absent=0
    for g,s,i,b,h in np.ndindex(2,6,2,4,3):
        name=f'{g}-{s}-{i}-{b}-{h}.npz'
        with np.load(OUT/'wall'/name) as z,np.load(OUT/'axial'/name) as r:
            gate=z['wall'][:,4]
            e=r['events']
        a=np.flatnonzero(e[:,18])
        y=np.flatnonzero(e[:,9])
        assert np.all(gate[y]==1)
        absent+=not len(a)
        if len(a) and a[0]+373<len(e):
            firsts.append((np.flatnonzero(gate>0)[0]-a[0],y[0]-a[0] if len(y) else -1))
        for u in y:
            prev=a[a<=u]
            events.append([s,h,u,u-prev[-1] if len(prev) else -1,
                           u-prev[prev<=u-373][-1] if any(prev<=u-373) else -1])
        for j,t in enumerate(a):
            if not 1000<=t<=8000 or (j and t-a[j-1]<2000) or (j+1<len(a) and a[j+1]-t<3000):continue
            def first(mask):
                hits=np.flatnonzero(mask)
                return hits[0] if len(hits) else -1
            rise=first(gate[t:t+3000]>0)
            full=first(gate[t:t+3000]==1)
            spike=first(e[t:t+3000,9])
            rows.append([g,s,h,spike,rise,full,t,j,t-a[j-1] if j else -1,gate[t-1],gate[t+372],gate[t+373],t-y[y<t][-1] if any(y<t) else -1])
    print(absent,'initial all',len(firsts),Counter(row[0] for row in firsts),Counter(row[1] for row in firsts).most_common(8))
    r=np.array(rows)
    ref=np.load(OUT/'latency.npy')
    np.testing.assert_array_equal(r[:,:5],ref[:,[0,1,2,3,8]])
    for name,sub in [('all',r),('first',r[r[:,7]==0]),('later',r[r[:,7]>0])]:
        print(name,len(sub),'rise/full',Counter(map(tuple,sub[:,4:6].astype(int).tolist())).most_common(10))
        print('gate before,372,373',np.percentile(sub[:,9:12],[0,50,100],0))
        print('spike before/equal/after 373/absent',sum((sub[:,3]>=0)&(sub[:,3]<373)),sum(sub[:,3]==373),sum(sub[:,3]>373),sum(sub[:,3]<0))
        for z in [sub[sub[:,4]==0],sub[sub[:,4]==373]]:
            if len(z):
                q=z[z[:,3]>=0,3]
                print('gate',z[0,4],len(z),'spikes',len(q),np.percentile(q,[0,25,50,75,100]) if len(q) else None,'within 5',sum(q-z[0,4]<=5))
    late=r[(r[:,7]>0)&(r[:,3]>=0)]
    print('late intervals',Counter((late[:,3]+late[:,12]).astype(int).tolist()).most_common(8),sum(late[:,12]<0))
    x=np.array(events)
    print('all spikes',len(x),'never prior',sum(x[:,3]<0),'none 373 earlier',sum(x[:,4]<0))
    for k in (0,1,2,3,4,5,None):
        a=x[x[:,0]==k] if k is not None else x
        print(k,len(a),'recent bins',np.histogram(a[:,3],[-1,0,373,374,1001,2001,3001,11001])[0],
              'eligible bins',np.histogram(a[:,4],[-1,0,374,1001,2001,3001,11001])[0])
    print('earliest elapsed',np.percentile(x[:,4],[0,25,50,75,100]))
if __name__=='__main__':
    main()
