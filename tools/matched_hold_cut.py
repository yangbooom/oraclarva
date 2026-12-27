"""Matched B gradient replay removing only delayed posture-copy synapses."""
from matched_field import (SOURCE,ORDERS,ARMS,graph_for,ix,json,np,os,subprocess,
                           tempfile,Path,ThreadPoolExecutor,shutil,prepare)
from hold_transfer_cut import cut

DEST=SOURCE.parent/'matched_hold_cut98'


def run(exe,folder,s):
    assert len(list(prepare(folder,s)))==8
    hold=folder/'cast.hold'
    hold.write_text(cut(hold.read_text()))
    digest=ix.base.digest(hold)
    channels=ix.base.digest(folder/'brain.orn')
    refs=json.loads((SOURCE/f'{s}.json').read_text())
    for o in ORDERS:
        for arm in ARMS:
            shutil.copyfile(graph_for(s,o,arm),folder/'brain.olb')
            graph=ix.base.digest(folder/'brain.olb')
            for k in (-1,1):
                r,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,arm,k)]
                assert r['graph']==graph and r['channels']==channels
                path=DEST/f'{s}-{o}-{arm}-{k}.npz'
                if path.exists():
                    with np.load(path) as z:
                        assert z['graph']==graph and z['channels']==channels and z['hold']==digest
                        assert z['gy']==5000*k and z['trace'].shape==(20000,46)
                    continue
                raw=subprocess.check_output([exe,folder,'20000',str(5000*k)])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                with np.load(SOURCE/path.name) as z:
                    orig=z['trace']
                ticks=np.flatnonzero(orig[:,45])
                n=ticks[0]+1 if ticks.size else len(orig)
                np.testing.assert_array_equal(x[:n],orig[:n])
                tmp=path.with_suffix('.partial.npz')
                np.savez_compressed(tmp,trace=x,graph=graph,channels=channels,hold=digest,gy=k*5000)
                tmp.replace(path)
                print(path.name,flush=True)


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
