"""Replay matched gap and crossed reward graphs in the intact B odor field."""
from matched_replay import SOURCE,prepare
from sugar_cross import OUT,GAP,ORDERS,graph_for,ix,json,np,os
from delay_movement import ThreadPoolExecutor,Path,subprocess,tempfile,shutil


def run(exe,folder,s):
    refs=json.loads((SOURCE/f'{s}.json').read_text())
    channels=ix.base.digest(folder/'brain.orn')
    for root in (OUT,GAP):
        logs=json.loads((root/f'{s}.json').read_text())
        for o in ORDERS:
            for g in ('A+','B+'):
                tag=f'{s}-{o}-{g}'
                r,=[v for v in logs if (v['order'],v['group'])==(o,g)]
                assert r['paired']==ix.base.digest(graph_for(s,o,g))
                shutil.copyfile(root/f'{tag}.olb',folder/'brain.olb')
                assert r['graph']==ix.base.digest(folder/'brain.olb')
                for k in (-1,1):
                    ref,=[t for t in refs if (t['order'],t['arm'],t['sign'])==(o,g,k)]
                    assert ref['graph']==r['paired'] and ref['channels']==channels
                    path=root/'movement_b'/f'{tag}-{k}.npz'
                    if path.exists():
                        with np.load(path) as z:
                            assert z['graph'].item()==r['graph'] and z['channels'].item()==channels
                            assert z['gy'].item()==5000*k and z['trace'].shape==(20000,46)
                        continue
                    raw=subprocess.check_output([exe,folder,'20000',str(5000*k)])
                    x=np.frombuffer(raw,np.float64).reshape(20000,46)
                    assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                    with np.load(SOURCE/path.name) as z:
                        np.testing.assert_array_equal(x[0],z['trace'][0])
                    tmp=path.with_suffix('.partial.npz')
                    np.savez_compressed(tmp,trace=x,graph=r['graph'],channels=channels,gy=k*5000)
                    tmp.replace(path)
                    print(root.name,path.name,flush=True)


def main():
    assert os.environ['PYTHONHASHSEED']=='0'
    for root in (OUT,GAP):
        (root/'movement_b').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        jobs=[]
        for s in range(6):
            folder=root/str(s)
            folder.mkdir()
            assert len(list(prepare(folder,s)))==8
            jobs.append(pool.submit(run,exe,folder,s))
        for job in jobs:
            job.result()


if __name__=='__main__':
    main()
