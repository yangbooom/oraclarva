"""Matched B-odor closed loop with a longitudinal field, unchanged Step 98 physics."""
import shutil
from matched_replay import (SOURCE,ORDERS,graph_for,prepare,ix,json,np,os,subprocess,
                            tempfile,Path,ThreadPoolExecutor)
from verify_matched_movement import ARMS

DEST=SOURCE.parent/'matched_longitudinal98'


def run(exe,folder,s):
    rows=json.loads((SOURCE/f'{s}.json').read_text())
    for o in ORDERS:
        for a in ARMS:
            graph=graph_for(s,o,a)
            shutil.copyfile(graph,folder/'brain.olb')
            for k in (-1,1):
                r,=[r for r in rows if (r['order'],r['arm'],r['sign'])==(o,a,k)]
                assert r['seed']==s and ix.base.digest(folder/'brain.olb')==r['graph']
                assert ix.base.digest(folder/'brain.orn')==r['channels']
                raw=subprocess.check_output([exe,folder,str(k*ix.base.d.GRADIENT)])
                x=np.frombuffer(raw,np.float64).reshape(20000,53)
                assert np.isfinite(x).all() and np.isin(x[:,39:46],[0,1]).all()
                np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
                with np.load(SOURCE/f'{s}-{o}-{a}-{k}.npz') as z:
                    np.testing.assert_array_equal(x[0,:46],z['trace'][0])
                np.savez_compressed(DEST/f'{s}-{o}-{a}-{k}.npz',trace=x,graph=r['graph'],
                                    channels=r['channels'],gx=k*ix.base.d.GRADIENT)
            print(s,o,a,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True,driver='longitudinal_probe')
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                jobs.append(pool.submit(run,exe,folder,s))
            for job in jobs:
                job.result()
