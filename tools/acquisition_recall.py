"""Within each sign realization compare changing acquisition vs retrieval draws."""
from balanced_dynamic import (DEST,ix,np,os,Path,tempfile,ThreadPoolExecutor,
                              subprocess,main,restore)
from acquisition_cross import OUT


def replay(root,jobs,st):
    exe=root/'replay'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_PULSE_CLOCK','-DORACLARVA_NATIVE_KEY_ONLY',
        *(native/f'{k}.cpp' for k in ('lif_core','mobile_brain','mobile_plasticity','balanced_cross')),
        '-o',exe],check=True)
    with np.load(DEST/'onset.npz') as z: times=z['onset']
    with np.load(DEST/'cross.npz') as z: ref=z['panel']
    ctx=ix.learned._C['ctx']
    graphs={}
    for s in range(5):
        net=ctx.network(s)
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,root/'check.olb')
        with np.load(OUT/f'{s}.npz') as z: weights=z['weights']
        for r,i,b in np.ndindex(6,2,2):
            p.km[:]=weights[r,i,b]
            graph=root/f'weights-{s}-{r}-{i}-{b}.olb'
            ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
            graphs[s,i,b,r]=graph,ix.base.digest(graph)
    work={}
    for (folder,sha,ch,hist),items in jobs.items():
        for (s,i,g,a,h),_,c,_ in items:
            if s==5 or g not in (1,2) or a or h>=4: continue
            for r in range(6):
                graph,digest=graphs[s,i,g-1,r]
                if r==s: assert digest==sha
                work.setdefault((folder,digest,hist),[]).append(((s,i,h,g-1,r),graph,c))
    panel=np.full((5,2,4,2,6,2,53),-1,np.int64)
    def run(job):
        (folder,_,_),items=job
        (s,i,h,b,r),graph,c=items[0]
        t=times[s,i,h]
        raw=subprocess.check_output([exe,folder,graph,str(t)],input=c[:t+2000].tobytes())
        v=np.frombuffer(raw,np.int64).reshape(2,53)
        for key,_,_ in items:
            s,i,h,b,r=key
            assert times[s,i,h]==t
            if r==s: np.testing.assert_array_equal(v,ref[s,i,h,b,s,[s,6]])
            panel[key]=v
    print('unique',len(work),flush=True)
    with ThreadPoolExecutor(5) as pool:
        for n,_ in enumerate(pool.map(run,work.items()),1):
            if n%100==0: print(n,flush=True)
    assert panel.min()>=0
    np.save(OUT/'recall.npy',panel)
    def value(x):
        d=x[...,:-1,:]-x[...,[-1],:]
        y=d[:,:,:,0]-d[:,:,:,1]
        return y[...,5+st['app_local']].mean(-1)-y[...,5+st['av_local']].mean(-1)
    a=value(panel)[...,0]
    b=np.stack([value(ref[s:s+1,:,:,:,s])[0] for s in range(5)])
    for s in range(5): np.testing.assert_allclose(a[s,:,:,s],b[s,:,:,s])
    for name,x in [('train',a),('recall',b)]:
        print(name,x.var(-1).mean((1,2)).round(3),x.mean((1,2)).round(2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),replay)
