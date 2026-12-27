"""Replay both paths for every training seed on the same two frozen brains."""
from mbe_restore import (A,B,CROSS,GAP,OUT,ORDERS,ix,paths,bundle,np,json,os,
                         Path,tempfile,ThreadPoolExecutor,subprocess,shutil)
from matched_replay import concentrations


def replay(exe,folder,o,e,odor,k,source,s=4):
    base,gap,restored=paths(s,o,e)
    reuse=gap.read_bytes()==restored.read_bytes()
    if k:
        root=(A if odor=='A' else B) if o[e]=='A' else CROSS
        if source:
            root=GAP
        if root in (GAP,CROSS):
            root=root/('movement' if odor=='A' else 'movement_b')
        label=o[e] if source else 'A'
        path=root/f'{s}-{o}-{label}+-{k}.npz'
        if source and not reuse:
            path=OUT/f'{s}-{o}-{e}-{odor}-{k}.npz'
        with np.load(path) as z:
            if 'graph' in z:
                assert z['graph'].item()==ix.base.digest(restored if source else base)
                assert z['channels'].item()==ix.base.digest(folder/'brain.orn') and z['gy'].item()==k*5000
            trace=z['trace']
        width=float((folder/'body.params').read_text().split()[21])/1000
        c=concentrations(trace,k,width)
    else:
        c=np.full((20000,2),.5)
    raw=subprocess.check_output([exe,folder,base,restored],input=c.tobytes())
    x=np.frombuffer(raw,np.int64).reshape(20000,2,9)
    if k:
        np.testing.assert_array_equal(x[:,source,5:7].any(1),trace[:,45])
    key=f'{o}-{e}-{odor}-{k}-{source}'
    np.savez_compressed(OUT/'panel'/f'{s}-{key}.npz',events=x,concentration=c)
    result={}
    for name,cols in [('j1',[7,8]),('steer',[0,1]),('pdm',[4]),('cast',[5,6])]:
        t=np.flatnonzero((x[:,0,cols]!=x[:,1,cols]).any(1))
        result[name]=int(t[0]) if len(t) else None
    return f'{s}-{key}',result


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    (OUT/'panel').mkdir(exist_ok=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    native=ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=root/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN','-I',native,*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','hjk_sensory_replay')),
                        '-o',exe],check=True)
        jobs=[]
        for s in range(6):
            original=bundle(root,ctx,labels,ref,s)
            for odor in 'AB':
                folder=root/f'{s}{odor}'
                shutil.copytree(original,folder)
                shutil.copyfile(folder/f'{odor}.orn',folder/'brain.orn')
                for o in ORDERS:
                    for e in (0,1):
                        if odor=='A':
                            jobs.append(pool.submit(replay,exe,folder,o,e,'blank',0,0,s))
                        for k in (-1,1):
                            for source in (0,1):
                                jobs.append(pool.submit(replay,exe,folder,o,e,odor,k,source,s))
        results=dict(j.result() for j in jobs)
        assert len(results)==216
        (OUT/'panel/report.json').write_text(json.dumps(results,indent=2))
