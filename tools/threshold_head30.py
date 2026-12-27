"""Original threshold-eight, all movement before and after the first head angle."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,np,components

def parts(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    center=p.mean(1)
    d=np.diff(center,axis=0,prepend=center[:1])
    d[0,1]=center[0,1]
    axis=np.vstack(([-1.,0.],p[:-1,6]-p[:-1,12]))
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    q=(axis*d).sum(1)
    v=np.stack([d[:,1],np.maximum(q,0)*axis[:,1],np.minimum(q,0)*axis[:,1],
                d[:,1]-q*axis[:,1]],1).cumsum(0)
    c=components(x)
    np.testing.assert_allclose(v[-1],[c[n] for n in ('center','forward','backward','lateral')],atol=1e-8,rtol=0)
    return p,v

panel=np.load(MOTION/'panel.npz')['center']
rows=[]
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    k=2*j-1
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as z:
        x=z['trace']
    p,v=parts(x)
    assert abs(panel[key][0]-v[-1,0])<1e-8
    for node in (3,1):
        d=p[:,0]-p[:,node]
        angle=np.degrees(np.arctan2(d[:,1],-d[:,0]))
        hits=np.flatnonzero(abs(angle)>=30)
        t=int(hits[0]) if hits.size else 19999
        side=np.sign(angle[t]) if hits.size else 0
        idx=np.minimum(19999,[t,t+1000,t+5000,t+10000,19999])
        blocks=np.diff(v[idx],axis=0,prepend=np.zeros((1,4)))
        rows.append((node,a,t,side,blocks,k*(1 if b==a else -1)/12,bool(x[:,45].any()),s,k))
for node in (3,1):
    w=[r for r in rows if r[0]==node]
    h=[r for r in w if r[3]]
    print(node,len(h),np.percentile([r[2]+1 for r in h],[0,50,100]),'absent with cast',sum(r[6] and not r[3] for r in w))
    print('aligned means',np.round(np.mean([r[3]*r[4] for r in h],0),3))
    print('absent mean abs Y',np.mean([abs(r[4][0,0]) for r in w if not r[3]]))
    for a in (0,1):
        for g in ('all','missing'):
            z=[r for r in w if r[1]==a and (g=='all' or not r[3])]
            y=np.sum([r[4]*r[5] for r in z],0)
            print(a,g,len(z),np.round(y,3), 'after',np.round(y[1:].sum(0),3))
