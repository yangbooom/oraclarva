"""Stored post-ten-second follow-up, paired common horizons only."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,np
from hold_transfer_cut import angles

def late(x,t,n):
    xy=x[t:t+n+1,:39].reshape(-1,13,3)[:,:,:2]
    h,r=angles(xy)
    d=xy[:,6]-xy[:,12]
    q=np.degrees(np.unwrap(np.arctan2(d[:,1],d[:,0])))
    start=h[0]
    h=h[:3001]-start
    peak=h[abs(h).argmax()]
    extra=np.flatnonzero(x[t+1:t+n+1,45])+1
    out=[]
    for z in (q,r):
        y=np.sign(peak)*(z-z[0])
        before=y[:10001].max()
        assert before<30
        hit=np.flatnonzero(y>=30)
        out.append([before,y[10000],y.max(),y[-1],y.argmax(),-y.min(),
                    hit[0] if hit.size else -1,len(extra),y.max()/abs(peak)*100,
                    y[:extra[0] if extra.size else None].max(),y[15000] if len(y)>15000 else np.nan,np.sign(peak),np.sign(np.sin(np.radians(peak+start)))])
    return np.array(out)

rows=[]
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    k=2*j-1
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as p, np.load(MOTION/('-'.join(map(str,key))+'.npz')) as z:
        pair=[v['trace'] for v in (p,z)]
    times=[np.flatnonzero(x[:,45]) for x in pair]
    if any(not len(c) or c[0]>=10000 for c in times):continue
    n=19999-max(c[0] for c in times)
    rows.append((key,n,np.array([[late(x,c[0],end) for x,c in zip(pair,times)]
                                for end in (n,19999)])))
assert len(rows)==60
for group in [None,*np.ndindex(2,2)]:
    subset=[(n,w) for key,n,w in rows if group is None or key[3:]==group]
    length=np.array([n for n,_ in subset])
    print(group,np.percentile(length,[0,50,100]),sum(length>=15000))
    data=np.stack([w for n,w in subset])
    for m in range(2):
        for i in range(2):
            w=data[:,0,m,i]
            full=data[:,1,m,i]
            edge=w[:,0]==w[:,1]
            print(m,i,'later,edge,laterEdge,hit30,end30,opp30',sum(w[:,4]>10000),sum(edge),sum(w[edge,4]>10000),sum(w[:,6]>0),sum(w[:,3]>=30),sum(w[:,5]>=30),
                'median peak/end/ratio, max, full max/opp, no recast max',np.round([*np.median(w[:,[2,3,8]],0),w[:,2].max(),full[:,2].max(),full[:,5].max(),full[:,9].max()],2))
            if group is None:
                print('15s',np.nanmedian(w[:,10]),'hits',[(rows[j][0],v[6],v[7],v[3]) for j,v in enumerate(full) if v[6]>0])
for m in range(2):
    for i in range(2):
        y=np.array([w[0,m,i] for key,n,w in rows])
        select=y[:,6]>=0
        print('details',m,i,np.percentile(y[select,6],[0,50,100]),sum(y[:,9]>=30),sum(y[select,7]==0),sum((y[select,12]*np.array([key[-1]*2-1 for key,n,w in rows])[select])>0))
