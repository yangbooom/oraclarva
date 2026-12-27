"""Closed-loop replay after restoring KC inputs to j1."""
from mbe_restore import (OUT, GAP, ix, paths, bundle, ThreadPoolExecutor, Path,
                         tempfile, subprocess, shutil, os, np, json)


def run(exe, folder, s, row, odor):
    o, e = row['order'], row['event']
    tag = f'{s}-{o}-{e}-{odor}'
    work = folder.parent/tag
    shutil.copytree(folder, work)
    shutil.copyfile(work/f'{odor}.orn', work/'brain.orn')
    shutil.copyfile(paths(s,o,e)[2], work/'brain.olb')
    ch = ix.base.digest(work/'brain.orn')
    graph = ix.base.digest(work/'brain.olb')
    assert graph == row['hashes'][2]
    for k in (-1,1):
        dest = OUT/f'{tag}-{k}.npz'
        gap = GAP/('movement' if odor=='A' else 'movement_b')/f'{s}-{o}-{o[e]}+-{k}.npz'
        with np.load(gap) as z:
            assert z['channels'].item()==ch and z['graph'].item()==row['hashes'][1]
            assert z['gy'].item()==5000*k
            first=z['trace'][0]
        if row['reuse']=='gap':
            assert graph==row['hashes'][1]
            continue
        if not dest.exists():
            raw=subprocess.check_output([exe,work,'20000',str(k*5000)])
            x=np.frombuffer(raw,np.float64).reshape(20000,46)
            assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
            np.testing.assert_array_equal(first,x[0])
            tmp=dest.with_suffix('.partial.npz')
            np.savez_compressed(tmp,trace=x,channels=ch,graph=graph,gy=k*5000)
            tmp.replace(dest)
        with np.load(dest) as z:
            assert z['graph'].item()==graph and z['channels'].item()==ch
            assert z['gy'].item()==5000*k and z['trace'].shape==(20000,46)
        print(dest.name,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        jobs=[]
        for s in range(6):
            folder=bundle(root,ctx,labels,ref,s)
            for row in json.loads((OUT/f'{s}.json').read_text()):
                for odor in 'AB':
                    jobs.append(pool.submit(run,exe,folder,s,row,odor))
        for j in jobs:
            j.result()
