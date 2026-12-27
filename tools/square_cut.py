"""Remove only MBE23-right to DPMlp Lar-right during frozen recall."""
from square_descending import OUT,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,prepare
from score_square_body import contrast
from dataclasses import replace


def main(root):
    native=ix.base.ROOT/'native'
    exe=root/'cut'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','square_cut')),'-o',exe],check=True)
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
        def recall(name):
            raw=subprocess.check_output([exe,folder/name,folder/'brain.orn',*odors[h]])
            return np.frombuffer(raw,np.int64)
        with np.load(OUT/f'{key}-{h}.npz') as z:
            assert z['graph']==sha
            original=recall('brain.olb')
            np.testing.assert_array_equal(original,z['counts'])
        return (g,s,i,r//2,r%2,h),np.stack([original,recall('cut.olb')])
    data=np.full((2,6,2,2,2,3,2,len(ids)),-1,np.int64)
    with ThreadPoolExecutor(6) as pool:
        for n,(key,c) in enumerate(pool.map(run,jobs),1):
            data[key]=c
            if n%96==0: print(n,flush=True)
    assert (data>=0).all()
    np.savez_compressed(OUT/'cut722.npz',counts=data)
    for arm in range(2):
        x=data[...,arm,:]
        c=contrast(np.stack([x[...,j],x[...,k],x[...,rest].sum(-1)],-1))
        print(arm,'abs sugar/punish',abs(c[0]-c[1]).sum((0,2)))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
