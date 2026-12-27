"""Host-only intervention on the positive odor-event probability at retrieval."""
from unittest.mock import patch
from matched_movement import DEST as SOURCE,prepare,ix,shutil,Path,json,np,tempfile,subprocess,ThreadPoolExecutor
from matched_a import graph_for,ORDERS
from shift_recovery import edit

OUT=SOURCE.parent/'odor_occupancy98'
ARMS=('B+','omit')


def build(root):
    native=root/'native'
    native.mkdir()
    for p in (ix.base.ROOT/'native').iterdir():
        if p.suffix in ('.cpp','.hpp','.h'):
            shutil.copyfile(p,native/p.name)
    edit(native/'mobile_brain.cpp','ProbeDraw(seed_,tick_,item.neuron) < item.rate_hz * 0.1 / 1000.0',
         'ProbeDraw(seed_,tick_,item.neuron) < -std::expm1(-item.rate_hz * 0.1 / 1000.0)')
    with patch.dict(ix.base.build.__globals__,ROOT=root):
        return ix.base.build(root,counter=True,thin=True)


def main(root):
    OUT.mkdir(exist_ok=True)
    exe=build(root)
    jobs={}
    for s in range(6):
        base=root/str(s)
        base.mkdir()
        assert len(list(prepare(base,s)))==8
        refs=json.loads((SOURCE/f'{s}.json').read_text())
        for o in ORDERS:
            for a in ARMS:
                graph=graph_for(s,o,a)
                digest=ix.base.digest(graph)
                folder=root/f'{s}-{o}-{a}'
                shutil.copytree(base,folder)
                shutil.copyfile(graph,folder/'brain.olb')
                for k in (-1,1):
                    ref,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,a,k)]
                    assert ref['graph']==digest and ref['channels']==ix.base.digest(folder/'brain.orn')
                    jobs.setdefault((s,digest,k),[]).append(folder)
    def simulate(job):
        (s,digest,k),folders=job
        x=np.frombuffer(subprocess.check_output([exe,folders[0],'20000',str(k*5000)]),np.float64).reshape(20000,46)
        assert np.isfinite(x).all() and np.isin(x[:,39:],(0,1)).all()
        for folder in folders:
            tag=f'{folder.name}-{k}'
            with np.load(SOURCE/f'{tag}.npz') as z:
                np.testing.assert_array_equal(x[0],z['trace'][0])
            np.savez_compressed(OUT/f'{tag}.npz',trace=x,graph=digest,gy=k*5000,
                                channels=ix.base.digest(folder/'brain.orn'))
        print(s,k,[p.name for p in folders],flush=True)
    print(len(jobs),'unique',flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(simulate,jobs.items()))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
