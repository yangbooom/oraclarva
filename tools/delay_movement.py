"""Yoked temporal control, evaluated in the intact A odor field."""
from concurrent.futures import ThreadPoolExecutor
from matched_delay import OUT,A,ix,np,json,ORDERS,graph_for,os,Path,tempfile,subprocess,shutil

DEST=OUT/'movement'


def run(exe,folder,s,root=OUT):
    dest=root/"movement"
    logs=json.loads((root/f'{s}.json').read_text())
    channels=ix.base.digest(folder/'brain.orn')
    for o in ORDERS:
        for g in ('A+','B+'):
            tag=f'{s}-{o}-{g}'
            r,=[t for t in logs if (t['order'],t['group'])==(o,g)]
            assert r['paired']==ix.base.digest(graph_for(s,o,g))
            shutil.copyfile(root/f'{tag}.olb',folder/'brain.olb')
            assert r['graph']==ix.base.digest(folder/'brain.olb')
            for k in (-1,1):
                name=f'{tag}-{k}.npz'
                with np.load(A/name) as z:
                    assert z['channels'].item()==channels and z['graph'].item()==r['paired']
                    first=z['trace'][0]
                path=dest/name
                if path.exists():
                    with np.load(path) as z:
                        assert z['channels'].item()==channels and z['graph'].item()==r['graph']
                        assert z['gy'].item()==5000*k and z['trace'].shape==(20000,46)
                    continue
                raw=subprocess.check_output([exe,folder,'20000',str(5000*k)])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                np.testing.assert_array_equal(x[0],first)
                tmp=dest/('partial-'+name)
                np.savez_compressed(tmp,trace=x,graph=r['graph'],channels=channels,gy=k*5000)
                tmp.replace(path)
                print(name,flush=True)


def main(training=OUT):
    assert os.environ['PYTHONHASHSEED']=='0'
    (training/"movement").mkdir(exist_ok=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned._C
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        jobs=[]
        for s in range(6):
            base=ix.base.ROOT/f'data/local/research98/seed{s}'
            assert ix.base.verify(base)['seed']==s
            folder=root/str(s)
            shutil.copytree(base,folder)
            channels=ix.base.SimpleNamespace(state=dict(odor_left=st['a_left'],odor_right=st['a_right']),groups=ctx.groups)
            ix.base.export_channels(folder/'brain.orn',channels,st['steer'],ref['parameters'],s)
            jobs.append(pool.submit(run,exe,folder,s,training))
        for job in jobs:
            job.result()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--cross",action="store_true")
    if parser.parse_args().cross:
        from sugar_cross import OUT as crossed
        main(crossed)
    else:
        main()
