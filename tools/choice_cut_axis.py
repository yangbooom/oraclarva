"""Read-only posterior direction and integrated side motion after sensory cutoff."""
from choice_cut import DEST,A,SOURCE,ORDERS,np,json,cutoff
from verify_choice_cut import contrast
from collections import Counter

def tracks(x):
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    d=p[:,6]-p[:,12]
    a=np.degrees(np.arctan2(d[:,1],-d[:,0]))
    assert abs(a).max()<90
    d/=np.linalg.norm(d,axis=1)[:,None]
    center=p.mean(1)
    axial=np.r_[0.,np.cumsum((np.diff(center,axis=0)*d[:-1]).sum(1)*d[:-1,1])]
    return np.stack((a,center[:,1]-axial,axial,center[:,1],p[:,12,1]),axis=1)

def onset(v):
    idx=np.flatnonzero(abs(v)>=1)
    return idx[0] if idx.size else 20000

report=json.loads((DEST/'report.json').read_text())
panel=np.zeros((6,2,2,2,2,3,5))
stats=[[],[]]
half=[[],[]]
for key in np.ndindex(6,2,2,2,2):
    s,i,b,a,j=key
    with np.load((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{2*j-1}.npz") as z:
        x=z['trace']
    ref=tracks(x)
    panel[key][0]=ref[-1]
    for m,arm in enumerate(('heading','fixed')):
        with np.load(DEST/arm/('-'.join(map(str,key))+'.npz')) as z:
            y=z['trace']
            assert z['cut']==cutoff(x,arm) and z['gy']==5000*(2*j-1)
            np.testing.assert_array_equal(x[:int(z['cut'])],y[:int(z['cut'])])
        t=tracks(y)
        panel[key][m+1]=t[-1]
        u,v=map(onset,(t-ref).T[:2])
        stats[m].append((u,v))
        if max(u,v)<20000:
            gap=abs(t[:,:2]-ref[:,:2])
            h=np.argmax(gap>=gap.max(0)*.5,axis=0)
            half[m].append(int(h[0]-h[1]))
for m,arm in enumerate(('original','heading','fixed')):
    z=panel[...,m,:]
    values=np.stack([contrast(q) for q in np.moveaxis(z,-1,0)],-1)
    np.testing.assert_allclose(values[:,:,3],report['heading' if not m else arm]['original' if not m else 'cut']['seed'],atol=1e-8,rtol=0)
    print(arm,'angle/lateral/axial/Y/tail',values.mean(0).round(3))
    print('r',np.corrcoef(z.reshape(-1,5).T)[0].round(3))
    if not m:continue
    d=z-panel[...,0,:]
    v=d.reshape(-1,5)
    q=v[np.max(abs(v),axis=1)>1e-8]
    print('changed',len(q),'r',np.corrcoef(q.T)[0].round(3),'concordant',sum(q[:,0]*q[:,1]>0))
    print('half',len(half[m-1]),sum(t>0 for t in half[m-1]),np.median(half[m-1]))
    print('times',Counter('neither' if u==v==20000 else 'only side' if u==20000 else 'only angle' if v==20000 else 'side' if v<u else 'angle' if u<v else 'tie' for u,v in stats[m-1]))
    print('per-seed r',[(len(w),round(float(np.corrcoef(w.T)[0,1]),3) if len(w)>1 else None) for a in d for w in [a.reshape(-1,5)[np.max(abs(a.reshape(-1,5)),1)>1e-8]]])
    print('delta both by seed',np.stack([contrast(q) for q in np.moveaxis(d,-1,0)],-1).mean(1).round(2))
