"""Branch matched networks at the first bilateral positive ORN threshold."""
from retention_transfer import (main,OUT,Path,tempfile,ThreadPoolExecutor,np,json,
                                subprocess,os)


def first(c):
    a=c[0].copy()
    for t,row in enumerate(c):
        a+=.001*(row-a)
        if min(row-a)*48000>=150:
            return t if t+2000<=len(c) else -1
    return -1


def summarize(panel,starts):
    rows=[]
    for s in range(6):
        means=[]
        for i in range(2):
            valid=starts[s,i]>=0
            if not valid.any():
                continue
            # history, omission, group, sugar, odor, arm, metric
            x=panel[s,i][valid]
            if not np.isfinite(x).all():
                raise ValueError('missing onset measurements')
            gain=x[:,:,:,0]-x[:,:,:,1]
            d=gain[:,:,0]-gain[:,:,1]
            d[:,:,1]*=-1
            means.append(d.mean((0,1)))
        if len(means)==1:
            raise ValueError('unbalanced training orders')
        if means:
            rows.append(np.mean(means,0))
    v=np.stack(rows)
    net=v[:,:,:-1]-v[:,:,-1:]
    ok=(net[...,0]>0)&(net[...,1]<0)
    return dict(mean=net.mean(0).tolist(),seed=net.tolist(),counts=ok.sum(0).tolist(),
                both=ok.all(1).sum(0).tolist(),eligible=(starts>=0).sum((1,2,3)).tolist())


def replay(exe,jobs,app,av):
    histories={}
    graphs={}
    for (folder,sha,h),items in jobs.items():
        for (s,i,u,b,m,j,a),g,c in items:
            histories[s,i,j,a]=(c,h)
            graphs[s,i,u,b,m,a]=(folder,g,sha)
    assert len(histories)==48 and len(graphs)==192
    starts=np.full((6,2,2,2),-1,dtype=int)
    panel=np.full((6,2,2,2,2,2,2,2,4,3),np.nan)
    work={}
    for (s,i,j,d),(c,h) in histories.items():
        t=starts[s,i,j,d]=first(c)
        if t<0:
            continue
        for u,b,m,a in np.ndindex(2,2,2,2):
            folder,g,sha=graphs[s,i,u,b,m,a]
            work.setdefault((folder,sha,h),[]).append(((s,i,j,d,u,b,m,a),g,c,t))
    assert (starts>=0).sum()==30
    def run(job):
        (folder,sha,h),items=job
        _,g,c,t=items[0]
        raw=subprocess.check_output([exe,folder,g,str(t)],input=c[:t+2000].tobytes())
        x=np.frombuffer(raw,np.int64).reshape(4,53)
        mb=x[:,5:]
        y=np.stack([(mb[:,app].mean(1)-mb[:,av].mean(1))/2,x[:,4]/4,x[:,3]/58],1)
        for key,_,_,_ in items:
            panel[key]=y
    print('unique',len(work),flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run,work.items()))
    result=summarize(panel,starts)
    np.savez_compressed(OUT/'onset.npz',starts=starts,panel=panel)
    (OUT/'onset.json').write_text(json.dumps(result,indent=2))
    print(result['counts'],result['both'],np.round(result['mean'],4))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),onset=replay)
