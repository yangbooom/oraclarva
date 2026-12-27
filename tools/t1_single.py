"""Remove only repeated T1 wave-to-motor rows in disposable frozen-body copies."""
from collections import Counter
import shutil
from matched_replay import SOURCE,prepare,graph_for,ix,Path,ThreadPoolExecutor,np,json,tempfile,subprocess

OUT=SOURCE.parent/'t1_single98'


def single(text):
    seen=Counter()
    out=[]
    for line in text.splitlines(keepends=True):
        parts=line.split()
        if parts[:2]==['synapse','153']:
            if len(parts)!=6 or parts[3:]!=['1.8e-09','excitatory','0']:
                raise ValueError('unexpected T1 edge')
            k=int(parts[2])
            seen[k]+=1
            if seen[k]>1:
                continue
        out.append(line)
    if set(seen)!=set(range(50)) or Counter(seen.values())!={1:42,2:8}:
        raise ValueError('wrong T1 multiplicities')
    return ''.join(out)


def run(exe,folder,s,k):
    name=f'{s}-AB-B+-{k}.npz'
    raw=subprocess.check_output([exe,folder,'20000',str(k*ix.base.d.GRADIENT)])
    x=np.frombuffer(raw,np.float64).reshape(20000,46)
    assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
    with np.load(SOURCE/name) as z:
        y=z['trace']
    np.testing.assert_array_equal(x[0],y[0])
    changed=np.flatnonzero((x[:,:39]!=y[:,:39]).any(1))
    a=np.flatnonzero(y[:,39])
    if len(changed):
        assert len(a) and changed[0]>a[0]
    delta=(x[-1,:39]-y[-1,:39]).reshape(13,3).mean(0)*1e6
    np.savez_compressed(OUT/name,trace=x,graph=ix.base.digest(folder/'brain.olb'),
                        thorax=ix.base.digest(folder/'thoracic.lif'),gy=k*ix.base.d.GRADIENT)
    row=dict(seed=s,sign=k,first=int(changed[0]) if len(changed) else None,
             a1=int(a[0]) if len(a) else None,dy=float(delta[1]),distance=float(np.linalg.norm(delta[:2])))
    print(row,flush=True)
    return row


def main():
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        with ThreadPoolExecutor(5) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                path=folder/'thoracic.lif'
                path.write_text(single(path.read_text()))
                shutil.copyfile(graph_for(s,'AB','B+'),folder/'brain.olb')
                refs=json.loads((SOURCE/f'{s}.json').read_text())
                for k in (-1,1):
                    rec,=[r for r in refs if (r['order'],r['arm'],r['sign'])==('AB','B+',k)]
                    assert rec['graph']==ix.base.digest(folder/'brain.olb')
                    assert rec['channels']==ix.base.digest(folder/'brain.orn')
                    jobs.append(pool.submit(run,exe,folder,s,k))
            rows=[j.result() for j in jobs]
    (OUT/'report.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
