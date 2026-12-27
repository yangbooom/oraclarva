"""Mirror versus identical world motion in stored no-sugar donor pairs."""
from threshold_motion import A,SOURCE,ORDERS,np,components
from hashlib import sha256

def measure(x):
    p=x[:,:39].reshape(-1,13,3)*1e6
    axis=p[:-1,6,:2]-p[:-1,12,:2]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    delta=np.diff(p[:,:,:2].mean(1),axis=0)
    q=(axis*delta).sum(1)
    y=components(x)
    np.testing.assert_allclose(y['forward']+y['backward'],q@axis[:,1],rtol=0,atol=1e-8)
    return p,np.array([y['center'],y['tail'],q.clip(0).sum(),q.clip(max=0).sum(),q.sum(),y['forward']+y['backward'],y['lateral']])

def first(v):
    idx=np.flatnonzero(v>=1)
    return idx[0]+1 if idx.size else 0

rows=[]
for s,i,a in np.ndindex(6,2,2):
    pair=[]
    for k in (-1,1):
        with np.load((A,SOURCE)[a]/f'{s}-{ORDERS[i]}-omit-{k}.npz') as z:
            x=z['trace']
            assert x.shape==(20000,46) and np.isfinite(x).all()
            pair.append((*measure(x),sha256(x[:,:39].tobytes()).hexdigest()))
    (p,v,h),(q,w,l)=pair
    mirror=np.linalg.norm(q-p*[1,-1,1],axis=2)
    direct=np.linalg.norm(q-p,axis=2)
    rows.append((s,i,a,first(mirror.max(1)),first(direct.max(1)),np.sqrt((mirror**2).mean()),np.sqrt((direct**2).mean()),(v[0]+w[0])/2,w-v,(h,l),v,w))
for s in range(6):
    g=[r for r in rows if r[0]==s]
    print(s,len(set(r[9] for r in g)),np.round(np.mean([r[3:8] for r in g],0),2),np.round(np.mean([r[8] for r in g],0),2),np.round(np.mean([[r[10][4],r[11][4]] for r in g],0),2))
print('unique',len(set(x for r in rows for x in r[9])))
print('same order',sum(rows[4*s+a][9]==rows[4*s+a+2][9] for s,a in np.ndindex(6,2)))
for a in (0,1,None):
    g=[r for r in rows if a is None or r[2]==a]
    print(a,len(g),'mirror first, direct first, same end sign, same closer, direct=0',
          sum(0<r[3]<r[4] for r in g),sum(0<r[4]<r[3] for r in g),sum(r[10][0]*r[11][0]>0 and r[3]>0 for r in g),sum(r[6]<r[5] for r in g),sum(r[4]==0 for r in g))
    print('means',np.round(np.mean([r[8] for r in g],0),2),'med abs',np.round(np.median([abs(r[8]) for r in g],0),2))
print('pairs',[(r[:5],round(r[5],2),round(r[6],2),round(r[8][4],2)) for r in rows[::4]])
g=[r for r in rows if r[4]]
print('delay',np.percentile([r[4]-r[3] for r in g],[0,50,100]),'center advantage',sum(r[8][0]>0 for r in g),'axial advantage',sum(r[8][4]>0 for r in g))
for a in [0,1]:
    print('by seed',a,np.round([[np.mean([r[8][i] for r in rows if r[0]==s and r[2]==a]) for i in (0,4)] for s in range(6)],2))
