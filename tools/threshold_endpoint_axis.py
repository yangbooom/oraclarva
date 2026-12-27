"""Check absolute final heading against lateral displacement for all 96 pairs."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,np,components,assess
from collections import Counter

def endpoint(x):
    v=components(x)
    p=x[-1,:39].reshape(13,3)
    d=p[6]-p[12]
    return [np.degrees(np.arctan2(d[1],-d[0])),v['center'],v['forward'],v['backward'],
            v['lateral'],v['tail'],x[:,45].sum()]

data=np.empty((6,2,2,2,2,2,7))
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    k=2*j-1
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as p, np.load(MOTION/('-'.join(map(str,key))+'.npz')) as z:
        data[key]=[endpoint(v['trace']) for v in (p,z)]
np.testing.assert_allclose(data[...,1],np.load(MOTION/'panel.npz')['center'],rtol=0,atol=1e-8)
np.testing.assert_allclose(data[...,1],data[...,2:5].sum(-1),rtol=0,atol=1e-8)

print("noise",np.max(abs(data[data[...,6]==0][:,:2]),0))
data[abs(data)<1e-8]=0
def show(v):
    h,y,f,b,l,t,c=v.T
    same=h*y>0
    print(len(h),'angle',np.round([h.min(),h.max()],3),'same,opposite,zero',sum(same),sum(h*y<0),sum(h*y==0),
          'r(center,side,tail)',np.round([np.corrcoef(h,k)[0,1] if h.std()>0 and k.std()>0 else np.nan for k in (y,l,t)],3),
          'opp lateral',sum((h*y<0)&(l*y>0)),'opp backward',sum((h*y<0)&(b*y>0)),
          '30',sum(abs(h)>=30),sum((abs(h)>=30)&same))
for m in range(2):
    x=data[...,m,:]
    print('threshold',8-2*m)
    v=x.reshape(-1,7)
    show(v)
    print('absent',len(v[v[:,6]==0]),np.round(np.max(abs(v[v[:,6]==0,:2]),0),6))
    show(v[v[:,6]>0])
    for s in range(6):
        print(s,end=' ')
        show(x[s].reshape(-1,7))
    for d in range(2):
        print(d,assess(x[...,d])['seed'],assess(x[...,d])['mean'])
    for a,j in np.ndindex(2,2):
        w=x[:,:,:,a,j].reshape(-1,7)
        print(a,j,'up angle, center, both',*((w[:,:2]*(2*j-1)>0).sum(0)),sum((w[:,:2]*(2*j-1)>0).all(1)))
print('paired changes')
show((data[...,1,:]-data[...,0,:]).reshape(-1,7))
