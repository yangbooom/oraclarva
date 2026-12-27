"""Step 98 host-only ablation of the hypothesized delayed posterior copy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
import numpy as np
from analyze_cast_transfer import measure
from analyze_cast_phase import phase
from export_research_bundle import ROOT, verify, digest
from check_native_research import build
from cross_indexed_order import FIRST, DEST as SECOND

DEST=FIRST.parent/'hold_transfer_cut98'


def cut(text):
    expected={f'synapse {i} {i-16} 2e-08 excitatory 100' for i in range(29,45)}
    lines=text.splitlines()
    removed=[r for r in lines if r in expected]
    if len(removed)!=16 or set(removed)!=expected:
        raise ValueError('unexpected copy circuit')
    return ''.join(r+'\n' for r in lines if r not in expected)


def angles(xy):
    def axis(i,j):
        d=xy[:,i].astype(float)-xy[:,j]
        return np.degrees(np.unwrap(np.arctan2(d[:,1],d[:,0])))
    return axis(0,3),axis(9,12)


def signed(head,rear,t):
    i=t//10
    delta=head[i:i+301]-head[i]
    peak=float(delta[np.argmax(abs(delta))])
    return peak,float(rear[i+500]-rear[i]),float(rear[i+1000]-rear[i])


def events(nodes,casts,waves,other=None,other_waves=None):
    head,rear=angles(nodes)
    if other is not None:
        h2,r2=angles(other)
    rows=[]
    for ref in measure(nodes,casts):
        t=ref['ms']
        peak,a,b=signed(head,rear,t)
        side=float(np.sign(peak))
        np.testing.assert_allclose([side*a,side*b],[ref['rear5'],ref['rear10']],atol=1e-9)
        row=dict(ms=t,peak=peak,rear5=side*a,rear10=side*b,wave=phase(waves,t)[1])
        if other is not None:
            p,c,d=signed(h2,r2,t)
            row.update(cut_peak=p,cut5=side*c,cut10=side*d,delta=side*(b-d),
                       cut_wave=phase(other_waves,t)[1])
        rows.append(row)
    return rows


def extract(x):
    if not np.isfinite(x).all() or not np.isin(x[:,39:],(0.,1.)).all():
        raise ValueError('bad trajectory')
    return ((x[::10,:39].reshape(-1,13,3)[:,:,:2]*1e6).astype(np.float32),
            np.flatnonzero(x[:,45]),[np.flatnonzero(x[:,38+i]) for i in range(5,0,-1)])


def run(job):
    exe,root,s=job
    path=DEST/f'{s}.npz'
    source=ROOT/f'data/local/research98/seed{s}'
    spec=verify(source)
    if spec['seed']!=s:
        raise ValueError('wrong seed')
    work=root/str(s)
    work.mkdir()
    for name in spec['files']:
        shutil.copyfile(source/name,work/name)
    hold=work/'cast.hold'
    hold.write_text(cut(hold.read_text()))
    if not path.exists():
        raw=subprocess.check_output([exe,work,'120000'])
        x=np.frombuffer(raw,np.float64).reshape(120000,46)
        np.savez_compressed(work/'out.npz',trace=x,hold=digest(hold))
        (work/'out.npz').replace(path)
    with np.load(path) as z:
        if str(z['hold'])!=digest(hold):
            raise ValueError('wrong ablation')
        nodes,casts,waves=extract(z['trace'])
    with np.load(FIRST.parent/f'crawl_v98/seed{s}.npz') as ref:
        np.testing.assert_array_equal(casts,ref['casts'])
        rows=events(ref['nodes_um'],casts,[ref[f'spikes_A{i}'] for i in range(5,0,-1)],nodes,waves)
    print(s,len(rows),flush=True)
    return rows


def learning():
    rows=[]
    for slot,root in enumerate((FIRST,SECOND),1):
        for s in range(6):
            folder=root/'intact/paired'/f'seed{s}'
            paths=sorted(folder.glob('*.npz'))
            if len(paths)!=8:
                raise ValueError('missing learned trials')
            for path in paths:
                with np.load(path) as z:
                    for r in events(*extract(z['trace'])):
                        rows.append(dict(seed=s,slot=slot,trial=path.stem,**r))
    return rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        exe=build(root)
        with ThreadPoolExecutor(6) as pool:
            rows=list(pool.map(run,[(exe,root,s) for s in range(6)]))
    if list(map(len,rows))!=[5,4,5,4,3,4]:
        raise ValueError('unmatched cast windows')
    med=[float(np.median([r['delta'] for r in seed])) for seed in rows]
    result=dict(events=rows,medians=med,mean=float(np.mean(med)),positive=sum(x>0 for x in med))
    (DEST/'report.json').write_text(json.dumps(result,indent=2))
    print(med,result['mean'],result['positive'])
