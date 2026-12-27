"""Paired first-cast timing and posterior transfer in stored acquisition trials."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,np
from hold_transfer_cut import angles
from collections import Counter

def read(x,k):
    c=np.flatnonzero(x[:,45])
    t=int(c[0]) if len(c) else 20000
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]
    h,r=angles(p)
    d=p[:,6]-p[:,12]
    q=np.degrees(np.unwrap(np.arctan2(d[:,1],d[:,0])))
    vals=[]
    if t+3000<len(x):
        dh=h[t:t+3001]-h[t]
        side=np.sign(dh[np.argmax(abs(dh))])
        for u in [1000,5000,10000]:
            if t+u<len(x):
                vals.append([side*k,side*(r[t+u]-r[t]),side*(q[t+u]-q[t]),k*(q[t+u]-q[t])])
    return t,len(c),vals,p[:,:,1].mean(1)*1e6

panel=np.load(MOTION/'panel.npz')['center']
rows=[]
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    k=2*j-1
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as p, np.load(MOTION/('-'.join(map(str,key))+'.npz')) as z:
        pair=[read(v['trace'],k) for v in (p,z)]
    np.testing.assert_allclose([w[3][-1] for w in pair],panel[key],atol=1e-8,rtol=0)
    t=min(v[0] for v in pair)
    dy=(pair[1][3]-pair[0][3])*k*(1 if b==a else -1)/12
    idx=np.minimum(19999,t+np.array([0,1000,5000,10000,20000]))
    rows.append((s,a,k,pair,dy[idx]))
for a,k in np.ndindex(2,2):
    z=[v for v in rows if v[1:3]==(a,2*k-1)]
    print('odor,sign',a,2*k-1,'delta',np.round(sum(v[4] for v in z),3))
    print('same first',sum(w[0][0]==w[1][0] for *_,w,_ in z))
    for m in range(2):
        w=[v[3][m] for v in z]
        print('casts, present, median first',sum(v[1] for v in w),sum(v[1]>0 for v in w),np.median([v[0] for v in w if v[1]]))
    for u in range(3):
        v=np.array([[p[2][u] for p in r[3]] for r in z if min(len(p[2]) for p in r[3])>u])
        print(u,len(v),'up head, rear, axis, aligned axis,30', (v[:,:,0]>0).sum(0),np.round(np.median(v[:,:,1:],0),2).tolist(),(v[:,:,1:]>=30).sum(0).tolist())
    print('by seed',np.round([sum(v[4][-1] for v in z if v[0]==s) for s in range(6)],2))
print('first times',Counter((v[3][0][0]==v[3][1][0],v[3][0][0]==20000,v[3][1][0]==20000) for v in rows))
for a in (0,1):
    for k in (-1,1):
        for changed in (False,True):
            v=[r for r in rows if r[1:3]==(a,k) and (r[3][0][1]!=r[3][1][1])==changed]
            print(a,k,changed,len(v),np.round(sum(r[4] for r in v),2))
