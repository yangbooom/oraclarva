"""Single-region synaptic ablations with frozen original sensory histories."""
from hold_history import (OUT,cases,ix,graph_for,prepare,build,run,cut,os,Path,
                          tempfile,ThreadPoolExecutor,shutil,np,json)
from hashlib import sha256

DEST=OUT/'regions'
REGIONS={'thorax':range(29,33),'boundary':range(33,35),'abdomen':range(35,45)}


ABDOMEN={'a2':range(35,37),'a3_a6':range(37,45)}


def remove(text,region):
    cut(text)
    targets={f'synapse {i} {i-16} 2e-08 excitatory 100' for i in (REGIONS|ABDOMEN)[region]}
    lines=text.splitlines()
    kept=[line for line in lines if line not in targets]
    if len(lines)-len(kept)!=len(targets):
        raise ValueError('unexpected regional copy count')
    return ''.join(line+'\n' for line in kept)


def unique():
    keys=cases()
    for i in (0,1):
        with np.load(OUT/f'3-AB-omit-1_{i}0.npz') as a,np.load(OUT/f'3-BA-omit-1_{i}0.npz') as b:
            np.testing.assert_array_equal(a['trace'],b['trace'])
    assert graph_for(3,'AB','omit').read_bytes()==graph_for(3,'BA','omit').read_bytes()
    return [key for key in keys if key!=(3,'BA','omit',1)]


def task(exe,work,key,region):
    s,o,a,k=key
    tag='-'.join(map(str,key))
    folder=work.parent/f'{tag}_{region}'
    shutil.copytree(work,folder)
    shutil.copyfile(graph_for(s,o,a),folder/'brain.olb')
    hold=folder/'cast.hold'
    hold.write_text(remove(hold.read_text(),region))
    with np.load(OUT/f'{tag}_00.npz') as z:
        ref=z['trace']
    c=ref[:,53:].copy()
    meta=dict(hold=ix.base.digest(hold),graph=ix.base.digest(folder/'brain.olb'),
              channels=ix.base.digest(folder/'brain.orn'),history=sha256(c).hexdigest())
    path=DEST/f'{tag}_{region}.npz'
    if path.exists():
        with np.load(path) as z:
            assert all(z[n].item()==v for n,v in meta.items())
            x=z['trace']
    else:
        x=run(exe,folder,c)
    np.testing.assert_array_equal(x[:,46:],ref[:,46:])
    n=np.flatnonzero(ref[:,45])[0]+1
    np.testing.assert_array_equal(x[:n],ref[:n])
    if not path.exists():
        tmp=path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,trace=x,**meta)
        tmp.replace(path)
    print(path.name,flush=True)


def main(regions=REGIONS):
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    keys=unique()
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=build(root)
        for s in (2,3):
            work=root/str(s)
            work.mkdir()
            assert len(list(prepare(work,s)))==8
        jobs=[pool.submit(task,exe,root/str(k[0]),k,r) for k in keys for r in regions]
        for j in jobs:
            j.result()


if __name__=='__main__':
    main()
