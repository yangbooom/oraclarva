"""Read-only decomposition of threshold-six vs eight initial acquisition."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,components,np,assess,json
from score_pregoro import trains
from collections import Counter

panel=np.load(MOTION/'panel.npz')['center']
summary=json.loads((MOTION/'score.json').read_text())
rows=[]
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    k=2*j-1
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz") as p, np.load(MOTION/('-'.join(map(str,key))+'.npz')) as q:
        x,y=p['trace'],q['trace']
        np.testing.assert_array_equal(x[0],y[0])
        assert q['gy']==k*5000
    v=np.array([[c[h] for h in ('center','forward','backward','lateral')] for c in map(components,(x,y))])
    np.testing.assert_allclose(panel[key],v[:,0],rtol=0,atol=1e-8)
    u,w=trains(x),trains(y)
    kind=('count' if len(u)!=len(w) else 'timing' if u!=w else
          'partial' if np.any(x[:,39:44]!=y[:,39:44]) else
          'A6' if np.any(x[:,44]!=y[:,44]) else 'same')
    rows.append((s,a,kind,len(u),len(w),np.any(x[:,45]!=y[:,45]),k*(1 if a==b else -1)*(v[1]-v[0])/12,
                 np.stack([z[:,39:45].sum(0) for z in (x,y)]),abs(v[1,0]-v[0,0])))
for t,h in enumerate(('8','6')):
    r=assess(panel[...,t])
    np.testing.assert_allclose(r['seed'],summary[h]['seed'])
    print(h,r['mean'],r['seed'])
for g in ['all','same','A6','partial','timing','count',*range(6)]:
    z=[r for r in rows if g=='all' or g in (r[0],r[2])]
    if not z:continue
    print(g,len(z),Counter((r[3],r[4]) for r in z),'cast',sum(r[5] for r in z),'median',round(np.median([r[8] for r in z]),2),
          'A/B',np.round([sum((r[6] for r in z if r[1]==a),np.zeros(4)) for a in (0,1)],3).tolist(),
          'events',np.sum([r[7] for r in z],0).astype(int).tolist())
for s in [*range(6),None]:
    p=[r for r in rows if s is None or r[0]==s]
    print(s,'complete',np.sum([r[3:5] for r in p],0),'up/down',sum(r[4]>r[3] for r in p),sum(r[4]<r[3] for r in p))
for s,i,b,a,j in np.ndindex(6,2,2,2,2):
    if s!=5:continue
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{2*j-1}.npz") as p, np.load(MOTION/f'{s}-{i}-{b}-{a}-{j}.npz') as q:
        x,y=p['trace'],q['trace']
        if len(trains(x))!=len(trains(y)):
            print('seed5',i,b,a,j,[(z[-1,:39:3]-z[0,:39:3]).mean()*1e6 for z in (x,y)],np.array_equal(x[:,:39],y[:,:39]))
