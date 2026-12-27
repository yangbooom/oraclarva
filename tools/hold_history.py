"""Cross observed histories on original and posterior-copy ablated bodies."""
from matched_hold_cut import (DEST,SOURCE,graph_for,ix,json,np,os,subprocess,
                              tempfile,Path,ThreadPoolExecutor,shutil,prepare,cut)
from matched_replay import concentrations
from t1_history import build,run
from relay_onset import compile_probe

OUT=DEST/'history'


def cases():
    rows=json.loads((DEST/'report.json').read_text())['panel']
    keys=[tuple(r['key']) for r in rows if r['metrics'][0]['status'] in ('eligible','unbracketed')
          and r['metrics'][1]['status']=='detected']
    assert len(set(keys))==len(keys)==8 and {v[0] for v in keys}=={2,3}
    return keys


def task(exe,probe,work,key):
    s,o,a,k=key
    name=f'{s}-{o}-{a}-{k}'
    folders=[work.parent/f'{name}_{i}' for i in range(2)]
    graph=graph_for(s,o,a)
    width=float((work/'body.params').read_text().split()[21])/1000
    refs=[]
    for i,folder in enumerate(folders):
        shutil.copytree(work,folder)
        shutil.copyfile(graph,folder/'brain.olb')
        if i:
            hold=folder/'cast.hold'
            hold.write_text(cut(hold.read_text()))
        with np.load((SOURCE,DEST)[i]/f'{name}.npz') as z:
            if i:
                for nm,p in [('graph',graph),('channels',folder/'brain.orn'),('hold',hold)]:
                    assert z[nm].item()==ix.base.digest(p)
            refs.append(z['trace'])
    c=[concentrations(x,k,width) for x in refs]
    raw=subprocess.check_output([probe,graph,work/'brain.orn',work/'ids'],input=np.column_stack(c).tobytes())
    values=np.frombuffer(raw,np.int64)
    dn=values[:-8].reshape(20000,2,5)
    onset=values[-8:]
    for i,j in ((0,0),(1,1),(0,1),(1,0)):
        path=OUT/f'{name}_{i}{j}.npz'
        if path.exists():
            with np.load(path) as z:
                x=z['trace']
        else:
            x=run(exe,folders[i],c[j])
        np.testing.assert_array_equal(x[:,46:51],dn[:,j])
        np.testing.assert_array_equal(x[:,53:],c[j])
        if i==j:
            np.testing.assert_array_equal(x[:,:46],refs[i])
        else:
            with np.load(OUT/f'{name}_{j}{j}.npz') as z:
                np.testing.assert_array_equal(x[:,46:],z['trace'][:,46:])
        if not path.exists():
            tmp=path.with_suffix('.partial.npz')
            np.savez_compressed(tmp,trace=x,onset=onset)
            tmp.replace(path)
        print(name,i,j,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=build(root)
        probe=compile_probe(root,'t1_onset.cpp')
        for s in (2,3):
            work=root/str(s)
            work.mkdir()
            assert len(list(prepare(work,s)))==8
            (work/'ids').write_text(' '.join(map(str,ix.learned.cond._S['odor_b'])))
        jobs=[pool.submit(task,exe,probe,root/str(key[0]),key) for key in cases()]
        for j in jobs:
            j.result()
