"""Decompose matched retraining movement into distance and heading terms."""
from verify_retention_motion import manifests,DEST,json,np
from matched_propulsion import travel,difference
from functools import lru_cache


def contrast(signed):
    if signed.shape!=(6,2,2,2,2,2) or not np.isfinite(signed).all():
        raise ValueError('incomplete paired differences')
    return (signed[:,:,:,0]-signed[:,:,:,1]).sum(3).mean((1,2))*[1,-1]


def lateral(x,k):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    tail=xy[:,12]
    axis=xy[:,6]-tail
    norm=np.linalg.norm(axis,axis=1)
    if (norm<=1e-9).any():
        raise ValueError('undefined posterior axis')
    axis=axis/norm[:,None]
    normal=np.stack([-axis[:,1],axis[:,0]],axis=1)
    offset=xy.mean(1)-tail
    # Rigidly transport the previous center offset in the posterior frame.
    rigid=((offset[:-1]*axis[:-1]).sum(1)[:,None]*axis[1:]
           +(offset[:-1]*normal[:-1]).sum(1)[:,None]*normal[1:])
    def project(v):
        return float(k*((v*normal[:-1]).sum(1)*normal[:-1,1]).sum())
    return np.array([project(np.diff(tail,axis=0)),project(rigid-offset[:-1]),
                     project(offset[1:]-rigid)])


def run(partial=False):
    panels,channels,_=manifests()
    @lru_cache(maxsize=12)
    def read(name):
        s,a,h,k=name[:-4].split('-',3)
        with np.load(DEST/name) as z:
            assert str(z['graph'])==h and str(z['channels'])==channels[int(s),int(a)]
            assert z['gy']==5000*int(k)
            x=z['trace']
            return x,travel(x,int(k)),lateral(x,int(k))
    rows=[]
    for s,i,u,b,j,a in np.ndindex(6,2,2,2,2,2):
        pair=[panels[0][','.join(map(str,(s,i,u,b,m,j,a)))] for m in range(2)]
        if partial and any(not (DEST/f).exists() for f in pair):
            continue
        (x,p,px),(y,q,py)=map(read,pair)
        np.testing.assert_array_equal(x[0,:39],y[0,:39])
        np.testing.assert_allclose((px-py).sum(),p['side']-q['side'],atol=1e-8,rtol=0)
        tail,rotation,shape=px-py
        def first(mask):
            times=np.flatnonzero(mask)
            return int(times[0]) if times.size else len(x)
        motion=first((x[:,:39]!=y[:,:39]).any(1))
        a6=first(x[:,44]!=y[:,44])
        rows.append(dict(seed=s,order=i,branch=u,group=b,k=2*j-1,odor=a,motion=motion,
                         a6=a6,tail=tail,rotation=rotation,shape=shape,**difference(p,q)))
    terms=('size','angle','back','side')
    sub=('tail','rotation','shape')
    ahead=[r for r in rows if r['a6']<r['motion']<20000]
    print('pairs',len(rows),'A6 before motion',len(ahead),'abs sums',
          {k:round(sum(abs(r[k]) for r in ahead),3) for k in terms+sub})
    if not partial:
        scores={k:contrast(np.array([r[k] for r in rows]).reshape(6,2,2,2,2,2))
                for k in (*terms,*sub,'center')}
        ref=json.loads((DEST/'score.json').read_text())['center']['seed']
        np.testing.assert_allclose(scores['center'],ref,atol=1e-8,rtol=0)
        np.testing.assert_allclose(sum(scores[k] for k in terms),ref,atol=1e-8,rtol=0)
        print({k:v.mean(0).round(3).tolist() for k,v in scores.items()})
        (DEST/'propulsion.json').write_text(json.dumps(dict(rows=rows,seed={k:v.tolist() for k,v in scores.items()})))
    return rows


if __name__=='__main__':
    import sys
    run('--partial' in sys.argv)
