"""Free movement after retraining, with matched sugar omission."""
from retention_transfer import (main,OUT,Path,tempfile,ThreadPoolExecutor,np,json,
                                subprocess,os,shutil,ix)
from indexed_kinematics import components

DEST=OUT/'motion'


def simulate(probe,jobs,app,av,*,stages=False):
    prefix="stages-" if stages else ""
    root=probe.parent
    workdir=root/'physics'
    workdir.mkdir()
    exe=ix.base.build(workdir,counter=True,thin=True)
    DEST.mkdir(exist_ok=True)
    unique={}
    for (folder,sha,_),items in jobs.items():
        for key,g,c in items:
            s,i,u,b,m,j,a=key
            unique.setdefault((s,a,sha,j),[]).append((key,folder,g))
    assert sum(map(len,unique.values()))==384
    def run(job):
        (s,a,sha,j),items=job
        _,folder,g=items[0]
        k=2*j-1
        ch=ix.base.digest(folder/'brain.orn')
        path=DEST/f'{s}-{a}-{sha}-{k}.npz'
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                d=Path(tmp)
                shutil.copytree(ix.base.ROOT/f'data/local/research98/seed{s}',d,dirs_exist_ok=True)
                shutil.copyfile(g,d/'brain.olb')
                shutil.copyfile(folder/'brain.orn',d/'brain.orn')
                assert ix.base.digest(d/'brain.olb')==sha
                raw=subprocess.check_output([exe,d,'20000',str(k*ix.base.d.GRADIENT)])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                tmpfile=path.with_suffix('.partial.npz')
                np.savez_compressed(tmpfile,trace=x,graph=sha,channels=ch,gy=k*ix.base.d.GRADIENT)
                tmpfile.replace(path)
        with np.load(path) as z:
            assert str(z['graph'])==sha and str(z['channels'])==ch and z['gy']==5000*k
            x=z['trace']
            assert x.shape==(20000,46) and np.isfinite(x).all()
            y=components(x)['center']
            np.testing.assert_allclose(y,x[-1,1:39:3].mean()*1e6,rtol=0,atol=1e-9)
        return [(key,path.name,y) for key,_,_ in items]
    print('unique',len(unique),flush=True)
    panel=np.full((6,2,2,2,2,2,2),np.nan)
    files={}
    with ThreadPoolExecutor(6) as pool:
        for n,rows in enumerate(pool.map(run,unique.items()),1):
            for key,name,y in rows:
                panel[key]=y
                files[','.join(map(str,key))]=name
            if n%12==0:
                print(n,flush=True)
    assert len(files)==384 and np.isfinite(panel).all()
    np.savez_compressed(DEST/(prefix+'panel.npz'),center=panel)
    (DEST/(prefix+'files.json')).write_text(json.dumps(files,indent=2))


if __name__=='__main__':
    import argparse
    from functools import partial
    parser=argparse.ArgumentParser()
    parser.add_argument("--stages",action="store_true")
    stages=parser.parse_args().stages
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),onset=partial(simulate,stages=stages),stages=stages)
