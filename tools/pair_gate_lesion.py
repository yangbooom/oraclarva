"""Ablate only the persistent Pair1 current in temporary diagnostic bundles."""
from matched_longitudinal import DEST,prepare,ix,json,np,os,subprocess,tempfile,Path,ThreadPoolExecutor,shutil,graph_for
from longitudinal_phases import trains,first
OUT=DEST/'pair_gate_cut'


def cut(text):
    lines=text.splitlines(keepends=True)
    if lines[4].split()!=['3','2.0','4e-09']:
        raise ValueError('unexpected Pair1 gate')
    lines[4]='3 2.0 0\n'
    return ''.join(lines)


def run(exe,folder,r):
    s,o,a,k=(r[key] for key in ('seed','order','arm','sign'))
    name=f'{s}-{o}-{a}-{k}.npz'
    shutil.copyfile(graph_for(s,o,a),folder/'brain.olb')
    with np.load(DEST/name) as z:
        x=z['trace']
        assert ix.base.digest(folder/'brain.olb')==str(z['graph'])
        assert ix.base.digest(folder/'brain.orn')==str(z['channels'])
    raw=subprocess.check_output([exe,folder,str(5000*k)])
    y=np.frombuffer(raw,np.float64).reshape(20000,53)
    assert np.isfinite(y).all()
    end=20000 if r['pair'] is None else r['pair']+1
    np.testing.assert_array_equal(x[:end],y[:end])
    np.savez_compressed(OUT/name,trace=y)
    t=r.get('t',0)
    return dict(name=name,pair=r['pair'],diff=first(x!=y),original=len(trains(x)),cut=len(trains(y)),
                restart=first(y[t+1:t+5001,43:44]),tail_dx=float((y[-1,36]-x[-1,36])*1e6),
                center_dx=float((y[-1,:39:3]-x[-1,:39:3]).mean()*1e6))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    rows=json.loads((DEST/'restart.json').read_text())
    chosen=[]
    for r in rows:
        with np.load(DEST/('axial-{seed}-{order}-{arm}-{sign}.npz'.format(**r))) as z:
            r['pair']=first(z['events'][:,4:5])
        if r['pair'] is not None or (r['seed'] in (0,5) and (r['order'],r['arm'],r['sign'])==('AB','B+',-1)):
            chosen.append(r)
    assert len(rows)==72 and len(chosen)==6
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True,driver='longitudinal_probe')
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for i,r in enumerate(chosen):
                folder=root/str(i)
                folder.mkdir()
                assert len(list(prepare(folder,r['seed'])))==8
                p=folder/'axial.bridge'
                p.write_text(cut(p.read_text()))
                jobs.append(pool.submit(run,exe,folder,r))
            results=[j.result() for j in jobs]
    print(results)
    (OUT/'report.json').write_text(json.dumps(results,indent=2))
