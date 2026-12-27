"""Remove only MBE23-right to DPMlp Lar-right during frozen recall."""
from square_descending import OUT,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,prepare
from score_square_body import contrast
from dataclasses import replace


def main(root):
    from score_square_body import measure
    import hashlib
    exe=ix.base.build(root,driver='square_body',counter=True,thin=True)
    dest=OUT/'cut722_body'
    dest.mkdir(exist_ok=True)
    reference=np.load(OUT/'cut722.npz')['counts']
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']+[[]]
    jobs=prepare(root,ref,ctx,st)
    nets=[ctx.network(s) for s in range(6)]
    ids=list(map(str,nets[0].skids))
    a,b,j,k=[ids.index(str(v)) for v in (6703240,8752697,10728318,10716080)]
    rest=np.setdiff1d(ctx.groups['dVNC_to_A8_A9'],[j,k])
    assert len(rest)==27
    for key,folder,sha,y,h in jobs:
        if h: continue
        s=int(key.split('-')[1])
        net=ix.restore(folder/'brain.olb',nets[s],s)
        assert list(map(str,net.skids))==ids and nets[s].contacts[a,b]==30
        w=net.weights.copy()
        w[a,b]=0
        w.eliminate_zeros()
        assert (w!=net.weights).nnz==1
        ix.base.export_graph(folder/'cut.olb',replace(net,weights=w),ctx.background_hz,ctx.background_mv,s)
        assert (ix.restore(folder/'cut.olb',nets[s],s).weights!=w).nnz==0
    def run(job):
        key,folder,sha,y,h=job
        g,s,i,r=map(int,key.split('-'))
        index=(g,s,i,r//2,r%2,h)
        path=dest/f'{key}-{h}.npz'
        digest=ix.base.digest(folder/'brain.olb')
        if not path.exists():
            raw=subprocess.check_output([exe,folder,*odors[h]])
            n=len(ids)
            a=np.frombuffer(raw,np.float64)
            head=a[:1000*(46+n)].reshape(1000,46+n)
            trace=np.vstack([head[:,:46],a[1000*(46+n):-n].reshape(10000,46)])
            np.testing.assert_array_equal(a[-n:],reference[index][1])
            tmp=path.with_suffix('.partial.npz')
            np.savez_compressed(tmp,trace=trace,graph=digest,counts=a[-n:],
                                prefix=hashlib.sha256(head.tobytes()).hexdigest())
            tmp.replace(path)
        with np.load(path) as z:
            assert digest==z['graph']
            np.testing.assert_array_equal(z['counts'],reference[index][1])
            return key,index,measure(z['trace']),str(z['prefix'])
    for key,folder,sha,y,h in jobs:
        if h==0:
            (folder/'cut.olb').replace(folder/'brain.olb')
    data=np.full((*reference.shape[:6],5),np.nan)
    prefixes={}
    with ThreadPoolExecutor(6) as pool:
        for n,(key,index,m,digest) in enumerate(pool.map(run,jobs),1):
            assert prefixes.setdefault(key,digest)==digest
            data[index]=m
            if n%24==0: print(n,flush=True)
    assert len(prefixes)==96 and np.isfinite(data).all()
    np.save(dest/'metrics.npy',data)
    for panel in (np.load(OUT/'metrics.npy'),data):
        c=contrast(panel)
        diff=(c[0]-c[1])[...,[3,0]]
        print('absolute',abs(diff).sum((0,2)),'signed',diff.mean((0,2)))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
