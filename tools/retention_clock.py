"""Hold the concentration field uniform while varying bilateral pulse onset."""
from retention_onset import (OUT,Path,tempfile,ThreadPoolExecutor,np,json,
                             subprocess,os,main,summarize)


def replay(exe,jobs,app,av):
    with np.load(OUT/'onset.npz') as z:
        starts=z['starts']
    graphs={}
    for (folder,sha,h),items in jobs.items():
        for (s,i,u,b,m,j,a),g,c in items:
            graphs[s,i,u,b,m,a]=(folder,sha,g)
    assert len(graphs)==192
    cache={}
    def run(job):
        (folder,sha,t),g=job
        raw=subprocess.check_output([exe,folder,g,str(t),'clock'])
        x=np.frombuffer(raw,np.int64).reshape(2,53)
        mb=x[:,5:]
        y=np.stack([(mb[:,app].mean(1)-mb[:,av].mean(1))/2,x[:,4]/4,x[:,3]/58],1)
        return (folder,sha,t),y[0]-y[1]
    def batch(keys):
        work={(folder,sha,int(t)):g for (folder,sha,g),t in keys}
        print('unique',len(work),flush=True)
        with ThreadPoolExecutor(6) as pool:
            cache.update(pool.map(run,work.items()))
    batch((g,1000) for g in graphs.values())
    ref=np.stack([np.load(OUT/f'pulse-{s}.npz')['panel'] for s in range(6)])
    for key,(folder,sha,g) in graphs.items():
        np.testing.assert_allclose(cache[folder,sha,1000],ref[key][1,1,[0,2,1]],atol=1e-12,rtol=0)
    print('192 matched',flush=True)
    batch((graph,t) for (s,i,*_),graph in graphs.items() for t in starts[s,i].flat if t>=0)
    panel=np.full((*starts.shape,2,2,2,2,2,3),np.nan)
    for (s,i,u,b,m,a),(folder,sha,g) in graphs.items():
        for j,d in np.ndindex(2,2):
            t=starts[s,i,j,d]
            if t>=0:
                panel[s,i,j,d,u,b,m,a]=[cache[folder,sha,k] for k in (1000,t)]
    # Reuse the original estimator with an explicit zero baseline for net effects.
    data=np.concatenate([panel,np.zeros_like(panel[...,:1,:])],axis=-2)
    result=summarize(data,starts)
    result['arms']=['1000ms','natural_time']
    np.savez_compressed(OUT/'clock.npz',panel=panel,starts=starts)
    (OUT/'clock.json').write_text(json.dumps(result,indent=2))
    print(result['counts'],result['both'],np.round(result['mean'],4))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),onset=replay)
