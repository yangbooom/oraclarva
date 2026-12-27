"""Frozen recall with 42 additional f1 targets and a return-edge control."""
from square_descending import OUT,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,prepare
from score_square_body import contrast
from dataclasses import replace


def main(root,background=False):
    native=ix.base.ROOT/'native'
    exe=root/'cut'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN',*(['-DORACLARVA_F1_BACKGROUND'] if background else []),*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','square_cut')),'-o',exe],check=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']+[[]]
    jobs=prepare(root,ref,ctx,st)
    nets=[ctx.network(s) for s in range(6)]
    from audit_candidate_sensory import SOURCE,json
    from oraclarva.brain_sim import build_network,SignPolicy
    from scipy import sparse
    graph=json.loads((SOURCE/'compiled/l1em_connectome_v0.json').read_text())
    extra=sorted(json.loads((OUT/'f1_boundary.json').read_text()),key=int)
    assert len(extra)==42
    n=len(nets[0].skids)
    ids=list(nets[0].skids)+extra
    cells={v['skid']:v for v in graph['neurons']}
    graph['neurons']=[cells[k] for k in ids]
    bg=np.r_[ctx.background_hz,np.full(len(extra),100. if background else 0.)]
    gains=np.ones(len(ids))
    for group,gain in ctx.input_gain.items():
        gains[ctx.gain_targets(group)]=gain
    ext=[]
    for s,net in enumerate(nets):
        raw=build_network(graph,SignPolicy(seed=s))
        assert raw.skids==ids
        raw.signs[:n]=net.signs
        ext.append(raw.reweighted(row_scale=np.r_[ctx.scale,np.ones(len(extra))],w_syn_mv=ctx.fit.W_BASE))
    for key,folder,sha,_,h in jobs:
        if h: continue
        s=int(key.split('-')[1])
        orig=ix.restore(folder/'brain.olb',nets[s],s)
        w=(ext[s].weights@sparse.diags(gains)).tocsr()
        for cut in (True,False):
            matrix=sparse.bmat([[orig.weights,w[:n,n:]],[None if cut else w[n:,:n],w[n:,n:]]],format='csr')
            assert (matrix[:n,:n]!=orig.weights).nnz==0
            ix.base.export_graph(folder/f'{cut}.olb',replace(ext[s],weights=matrix),bg,ctx.background_mv,s)
    def run(job):
        key,folder,sha,y,h=job
        g,s,i,r=map(int,key.split('-'))
        def recall(name):
            raw=subprocess.check_output([exe,folder/name,folder/'brain.orn',*odors[h]])
            return np.frombuffer(raw,np.int64)
        with np.load(OUT/f'{key}-{h}.npz') as z:
            assert z['graph']==sha
            original=recall('True.olb')
            np.testing.assert_array_equal(original[:n],z['counts'])
        return (g,s,i,r//2,r%2,h),np.stack([original,recall('False.olb')])
    data=np.full((2,6,2,2,2,3,2,len(ids)),-1,np.int64)
    with ThreadPoolExecutor(6) as pool:
        for number,(key,c) in enumerate(pool.map(run,jobs),1):
            data[key]=c
            if number%96==0: print(number,flush=True)
    assert (data>=0).all()
    np.savez_compressed(OUT/('f1_background.npz' if background else 'f1_expand.npz'),counts=data,extra=extra,signs=[t.signs for t in ext])
    for arm in range(2):
        x=data[...,arm,:]
        print('active',np.count_nonzero(x[...,n:].sum(tuple(range(6)))))
        c=contrast(np.stack([x[...,ctx.groups['dVNC_to_A8_A9']].sum(-1),
                             -x[...,ctx.groups['PDM-DN']].sum(-1)],-1))
        y=np.stack([c[0],c[0]-c[1]])
        print('joint', (y>0).all((0,2,3)).sum(0),'means',y.mean(1).round(2).tolist())


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("--background",action="store_true")
        main(Path(tmp),parser.parse_args().background)
