"""Odor A mirror trials on the same matched graphs used for odor B."""
from matched_longitudinal import (SOURCE,ORDERS,ARMS,graph_for,ix,json,np,os,subprocess,
                                 tempfile,Path,ThreadPoolExecutor,shutil)
from matched_omission import OUT,OMIT,load

DEST=SOURCE.parent/'matched_a98'


def run(exe,folder,s):
    records=json.loads((SOURCE/f'{s}.json').read_text())
    channels=ix.base.digest(folder/'brain.orn')
    for o in ORDERS:
        for a in ARMS:
            graph=graph_for(s,o,a)
            shutil.copyfile(graph,folder/'brain.olb')
            digest=ix.base.digest(folder/'brain.olb')
            for k in (-1,1):
                r,=[r for r in records if (r['order'],r['arm'],r['sign'])==(o,a,k)]
                assert r['graph']==digest and r['channels']!=channels
                name=f'{s}-{o}-{a}-{k}.npz'
                path=DEST/name
                if path.exists():
                    with np.load(path) as z:
                        assert z['channels'].item()==channels and z['graph'].item()==digest
                        assert z['gy'].item()==5000*k and z['trace'].shape==(20000,46)
                    continue
                raw=subprocess.check_output([exe,folder,'20000',str(k*ix.base.d.GRADIENT)])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                with np.load(SOURCE/name) as z:
                    np.testing.assert_array_equal(x[0],z['trace'][0])
                tmp=DEST/('partial-'+name)
                np.savez_compressed(tmp,trace=x,graph=digest,channels=channels,gy=k*ix.base.d.GRADIENT)
                tmp.replace(path)
                print(name,flush=True)


def main():
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned._C
    assert set(np.r_[st['a_left'],st['a_right']])==set(ix.learned.cond._S['odor_a'])
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        jobs=[]
        for s in range(6):
            load(OUT,s)
            load(OMIT,s)
            base=ix.base.ROOT/f'data/local/research98/seed{s}'
            assert ix.base.verify(base)['seed']==s
            folder=root/str(s)
            shutil.copytree(base,folder)
            channels=ix.base.SimpleNamespace(state=dict(odor_left=st['a_left'],odor_right=st['a_right']),groups=ctx.groups)
            ix.base.export_channels(folder/'brain.orn',channels,st['steer'],ref['parameters'],s)
            jobs.append(pool.submit(run,exe,folder,s))
        for job in jobs:
            job.result()


if __name__=='__main__':
    main()
