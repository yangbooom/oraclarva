"""Cross only learned KC to bilateral k1 synapses on fixed observed inputs."""
from dataclasses import replace
from matched_replay import (DEST as BASE,SOURCE,graph_for,ORDERS,GROUPS,prepare,ix,np,json,
                            subprocess,tempfile,Path,ThreadPoolExecutor,os)
from score_matched_replay import read,counts,panel

DEST=BASE.parent/'matched_k1_exchange98'


def swap(net,donor,kc,cols):
    w=net.weights.tolil(copy=True)
    target=donor.weights[kc][:,cols].toarray()
    w[np.ix_(kc,cols)]=target
    w=w.tocsr()
    w.eliminate_zeros()
    np.testing.assert_array_equal(w[kc][:,cols].toarray(),target)
    assert (w!=net.weights).nnz==np.count_nonzero(net.weights[kc][:,cols].toarray()!=target)
    return replace(net,weights=w)


def replay(exe,folder,s,o,graphs):
    for a,k in [('blank',0)]+[(g,k) for g in GROUPS for k in (-1,1)]:
        name=f'{s}-{o}-{a}-{k}'
        with np.load(BASE/f'{name}.npz') as z:
            c=z['concentration']
        raw=subprocess.check_output([exe,folder,*graphs],input=c.tobytes())
        x=np.frombuffer(raw,np.int64).reshape(20000,2,9)
        assert x.min()>=0 and x[:,:,5:7].max()<=1 and not x[0,:,:5].any()
        np.savez_compressed(DEST/f'{name}.npz',events=x,concentration=c,
                            graphs=[ix.base.digest(g) for g in graphs])
    print(s,o,flush=True)


def main():
    assert os.environ['PYTHONHASHSEED']=='0'
    assert (BASE/'verified.json').exists()
    DEST.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    m=json.loads((BASE.parent/'crossed_weights98/manifest.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','hjk_sensory_replay')),
                        '-o',exe],check=True)
        with ThreadPoolExecutor(3) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                st=ix.learned.cond._S
                ctx=ix.learned._C['ctx']
                net=ctx.network(s)
                kc,cols=st['kc'],st['mbon'][m['columns']['k']]
                assert [net.skids[i] for i in kc]==m['kc']
                assert [net.skids[i] for i in cols]==['16846805','18028397']
                with (folder/'mbon.txt').open('w') as f:
                    for group in ('app_local','av_local'):
                        ids=st['mbon'][st[group]]
                        print(len(ids),*ids,file=f)
                for o in ORDERS:
                    nets=[ix.restore(graph_for(s,o,g),net,s) for g in GROUPS]
                    graphs=[]
                    for i in range(2):
                        path=DEST/f'{s}-{o}-{i}.olb'
                        hybrid=swap(nets[i],nets[1-i],kc,cols)
                        ix.base.export_graph(path,hybrid,ctx.background_hz,ctx.background_mv,s)
                        assert (ix.restore(path,net,s).weights!=hybrid.weights).nnz==0
                        graphs.append(path)
                    jobs.append(pool.submit(replay,exe,folder,s,o,graphs))
            for job in jobs:
                job.result()


if __name__=='__main__':
    main()
