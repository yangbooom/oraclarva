"""Peak same-side posterior rotation in archived 10-s first-cast windows."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,np
from hold_transfer_cut import angles

def peaks(x):
    c=np.flatnonzero(x[:,45])
    if not c.size or c[0]+10000>=len(x):
        return None
    t=c[0]
    xy=x[t:t+10001,:39].reshape(-1,13,3)[:,:,:2]
    h,r=angles(xy)
    d=xy[:,6]-xy[:,12]
    q=np.degrees(np.unwrap(np.arctan2(d[:,1],d[:,0])))
    h=h[:3001]-h[0]
    j=abs(h).argmax()
    a=abs(h[j])
    assert a>0
    row=[a,j,int(np.sum(c<=t+10000))]
    for z in (q,r):
        y=np.sign(h[j])*(z-z[0])
        i=y.argmax()
        row.extend([y[i],i,y[i]/a,y[j:].max(),-y.min(),int((y>=30).sum())])
        assert max(y[[1000,5000,10000]])<30
    return row

rows=[]
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    k=2*j-1
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as p, np.load(MOTION/('-'.join(map(str,key))+'.npz')) as z:
        pair=[peaks(v['trace']) for v in (p,z)]
    if None not in pair:
        rows.append((key,np.array(pair)))
for group in [None,*np.ndindex(2,2)]:
    v=np.stack([r for key,r in rows if group is None or key[3:]==group])
    print(group,len(v))
    for m in range(2):
        w=v[:,m]
        print('head med/min',np.round([np.median(w[:,0]),w[:,0].min()],2))
        for i in (3,9):
            y=w[:,i:i+6]
            print(i,'med,max,ratio%,post-head med,opposite max,30+/opposite30+,peak before',
                  np.round([np.median(y[:,0]),y[:,0].max(),np.median(y[:,2])*100,np.median(y[:,3]),y[:,4].max()],2),
                  sum(y[:,0]>=30),sum(y[:,4]>=30),sum(y[:,1]<w[:,1]))
for m in range(2):
    for i in (3,9):
        key,r=max(rows,key=lambda kv: kv[1][m,i])
        print('max',m,i,key,r[m])
        print('hits',[(k,x[m,i],x[m,i+5]) for k,x in rows if x[m,i]>=30])
for m in (0,1):
    v=np.stack([r[m] for _,r in rows])
    print('post peak %, isolated, median isolated %, at endpoint',
          np.median(v[:,[6,12]]/v[:,0:1],axis=0)*100,sum(v[:,2]==1),
          np.median(v[v[:,2]==1][:,[5,11]],axis=0)*100,(v[:,[4,10]]==10000).sum(0))
