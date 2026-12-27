"""Run the matched reward panel without a spatial odor gradient."""
from matched_a import (SOURCE, ORDERS, ARMS, graph_for, ix, json, np, os,
                       subprocess, tempfile, Path, ThreadPoolExecutor, shutil)
from matched_movement import prepare

DEST=SOURCE.parent/'matched_field98'


def run(exe,folder,s):
    assert len(list(prepare(folder,s)))==8
    records=json.loads((SOURCE/f'{s}.json').read_text())
    channels=ix.base.digest(folder/'brain.orn')
    for o in ORDERS:
        for arm in ARMS:
            tag=f'{s}-{o}-{arm}'
            graph=graph_for(s,o,arm)
            digest=ix.base.digest(graph)
            refs=[r for r in records if (r['order'],r['arm'])==(o,arm)]
            assert len(refs)==2 and all(r['channels']==channels and r['graph']==digest for r in refs)
            dest=DEST/f'{tag}.npz'
            if not dest.exists():
                shutil.copyfile(graph,folder/'brain.olb')
                raw=subprocess.check_output([exe,folder,'20000','0'])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                with np.load(SOURCE/f'{tag}-1.npz') as z:
                    np.testing.assert_array_equal(x[0],z['trace'][0])
                tmp=dest.with_suffix('.partial.npz')
                np.savez_compressed(tmp,trace=x,graph=digest,channels=channels,gy=0)
                tmp.replace(dest)
            with np.load(dest) as z:
                assert z['graph'].item()==digest and z['channels'].item()==channels
                assert z['gy'].item()==0 and z['trace'].shape==(20000,46)
            print(tag,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        jobs=[]
        for s in range(6):
            folder=root/str(s)
            folder.mkdir()
            jobs.append(pool.submit(run,exe,folder,s))
        for job in jobs:
            job.result()
