"""One shared excitation change on immutable Step 98 training bundles."""
from matched_field import (SOURCE,graph_for,ix,json,np,os,subprocess,tempfile,
                           Path,ThreadPoolExecutor,shutil,prepare)
from hold_transfer_cut import extract,events

DEST=SOURCE.parent/'event150_98'


def change(text):
    lines=text.splitlines(keepends=True)
    for size in (348,174):
        entry=f'{size} 1500.0 1.0\n'
        if lines.count(entry)!=1:
            raise ValueError('unexpected excitation header')
        lines[lines.index(entry)]=f'{size} 150.0 1.0\n'
    return ''.join(lines)


def simulate(exe,folder,path,duration,k):
    meta={key:ix.base.digest(folder/name) for key,name in
          [('muscles','muscles.map'),('graph','brain.olb'),('channels','brain.orn')]}
    if path.exists():
        with np.load(path) as z:
            assert all(z[key].item()==v for key,v in meta.items()) and z['gy']==k*5000
            x=z['trace']
    else:
        args=[exe,folder,str(duration)]
        if k:
            args.append(str(k*5000))
        raw=subprocess.check_output(args)
        x=np.frombuffer(raw,np.float64).reshape(duration,46)
    assert x.shape==(duration,46) and np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
    if not path.exists():
        tmp=path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,trace=x,gy=k*5000,**meta)
        tmp.replace(path)
    print(path.name,flush=True)
    return x


def run(exe,root,s,field):
    src=ix.base.ROOT/f'data/local/research98/seed{s}'
    assert ix.base.verify(src)['seed']==s
    folder=root/str(s)
    if field:
        folder.mkdir()
        assert len(list(prepare(folder,s)))==8
    else:
        shutil.copytree(src,folder)
    path=folder/'muscles.map'
    path.write_text(change(path.read_text()))
    if not field:
        x=simulate(exe,folder,DEST/f'{s}.npz',120000,0)
        nodes,casts,waves=extract(x)
        with np.load(DEST.parent/f'crawl_v98/seed{s}.npz') as ref:
            np.testing.assert_array_equal(casts,ref['casts'])
            return events(ref['nodes_um'],casts,[ref[f'spikes_A{i}'] for i in range(5,0,-1)],nodes,waves)
    records=json.loads((SOURCE/f'{s}.json').read_text())
    for arm in ('B+','omit'):
        shutil.copyfile(graph_for(s,'AB',arm),folder/'brain.olb')
        for k in (-1,1):
            r,=[r for r in records if (r['order'],r['arm'],r['sign'])==('AB',arm,k)]
            assert r['graph']==ix.base.digest(folder/'brain.olb')
            assert r['channels']==ix.base.digest(folder/'brain.orn')
            simulate(exe,folder,DEST/f'{s}-AB-{arm}-{k}.npz',20000,k)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        for field in (False,True):
            work=root/str(field)
            work.mkdir()
            jobs=[pool.submit(run,exe,work,s,field) for s in range(6)]
            result=[j.result() for j in jobs]
            if not field:
                (DEST/'turns.json').write_text(json.dumps(result,indent=2))
