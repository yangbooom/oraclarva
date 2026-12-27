"""Reciprocal trained networks crossed with their own two physical trajectories."""
from balanced_dynamic import (main,DEST,CACHE,ix,np,os,Path,tempfile,ThreadPoolExecutor,
                              subprocess,hashlib)


def split(y):
    # last two axes: recipient network and path source
    if y.shape[-2:]!=(2,2) or not np.isfinite(y).all():
        raise ValueError('incomplete cross')
    net=y.mean(-1)[...,0]-y.mean(-1)[...,1]
    path=y.mean(-2)[...,0]-y.mean(-2)[...,1]
    np.testing.assert_allclose(net+path,y[...,0,0]-y[...,1,1],atol=1e-10)
    return net,path


def cross(root,jobs,st):
    ids=list(map(str,ix.learned._C['ctx'].network(0).skids))
    cells=[7+list(st['mbon']).index(ids.index(k)) for k in ('15398730','6703240')]
    from square_body import OUT
    with np.load(DEST/'dynamic.npz') as z:
        index={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    sources={}
    for (folder,sha,ch,digest),items in jobs.items():
        for key,graph,c,cast in items:
            if key[-1]<4: continue
            with np.load(CACHE/(index[key]+'.npz')) as z:
                assert z['graph']==sha and z['channels']==ch and z['history']==digest
                events=z['events']
            if cast is not None:
                np.testing.assert_array_equal(events[:,5:7].any(1),cast)
            sources[key]=(folder,graph,c,events.sum(0,dtype=np.int64))
    def run(key):
        s,i,m,h,j,b=key
        g=1+2*m+b
        folder,graph,_,own=sources[s,i,g,h,j+5]
        blank=sources[s,i,g,h,4][3]
        other=sources[s,i,1+2*m+1-b,h,j+5][2]
        raw=subprocess.check_output([root/'probe',folder,graph],input=other.tobytes())
        x=np.frombuffer(raw,np.int64).reshape(20000,55).sum(0)
        return key,own-blank,x-blank
    y=np.full((6,2,2,2,2,55,2,2),np.nan)
    with ThreadPoolExecutor(5) as pool:
        for n,(key,own,opposite) in enumerate(pool.map(run,np.ndindex(6,2,2,2,2,2)),1):
            *lead,b=key
            y[(*lead,slice(None),b,b)]=own
            y[(*lead,slice(None),b,1-b)]=opposite
            if n%48==0: print(n,flush=True)
    if (OUT/'n1_paths.npy').exists():
        np.testing.assert_array_equal(y[...,cells,:,:],np.load(OUT/'n1_paths.npy'))
    else:
        np.save(OUT/'n1_paths.npy',y[...,cells,:,:])
    np.save(OUT/'all_paths.npy',y)
    net,path=split(y)
    def align(a):
        return a.mean((1,4))*np.array([[1,-1],[-1,1]])[...,None]
    n,p=map(align,(net,path))
    with np.load(DEST/'dynamic.npz') as z:
        app,av=z['app'],z['av']
        from score_balanced_dynamic import aligned
        original=aligned(z['panel'],True)
    np.testing.assert_allclose((n+p)[...,cells],np.load(OUT/'n1_dynamic.npy')[2,...,:2])
    def readouts(x):
        return np.stack([x[...,cells].sum(-1),x[...,7+app].mean(-1)-x[...,7+av].mean(-1),
                         x[...,3],-x[...,4]],axis=-1)
    np.testing.assert_allclose(readouts(n+p)[...,1:],original[...,[0,2,1]]*[1,1,-1],atol=1e-10)
    for v in (n+p,n,p):
        a=readouts(v)
        print((a>0).all((1,2)).sum(0),a.mean(0).round(2).tolist())


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),clock=cross)
