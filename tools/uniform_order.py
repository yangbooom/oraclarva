"""Test whether movement diverges between learned graphs before field effects."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from cross_indexed_order import FIRST, DEST as SECOND, base

DEST = FIRST.parent/'uniform_order98'


def worker(exe, seed):
    d = base.d
    ref,ctx,labels = d.load_reference()
    d.cond._setup(base.ROOT/ref['fit'],d.ETA,da_threshold=d.THRESHOLD)
    folder = base.ROOT/'data/local/research98'/f'seed{seed}'
    spec = base.verify(folder)
    if spec['seed']!=seed:
        raise ValueError('seed mismatch')
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        work = Path(tmp)
        for name in spec['files']:
            if name!='brain.olb':
                shutil.copyfile(folder/name,work/name)
        for slot,root in enumerate((FIRST,SECOND),1):
            meta = json.loads((root/'intact/paired'/f'{seed}.json').read_text())
            for group in ('A+','B+'):
                dest = DEST/f'{seed}_{slot}_{group}.npz'
                trained,n = d.train_memory(ctx.network(seed),ctx,d.cond._S,seed,group,'paired',second=slot==2)
                base.export_graph(work/'brain.olb',trained,ctx.background_hz,ctx.background_mv,seed)
                graph = base.digest(work/'brain.olb')
                if {r['graph'] for r in meta['trials'] if r['group']==group}!={graph} or n!=meta['changed_weights'][group]:
                    raise ValueError('changed training')
                if dest.exists():
                    continue
                raw = subprocess.check_output([exe,work,'20000','0'])
                x = np.frombuffer(raw,np.float64).reshape(20000,46)
                if not np.isfinite(x).all():
                    raise ValueError('invalid trace')
                with (work/'trace.npz').open('wb') as stream:
                    np.savez_compressed(stream,trace=x,graph=graph)
                (work/'trace.npz').replace(dest)
                print(seed,slot,group,flush=True)


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def compare(a,b,fields):
    if set(fields)!={(o,k) for o in 'AB' for k in (-1,1)}:
        raise ValueError('incomplete probe')
    def diff(x,y):
        return first(np.any(x[:,:39]!=y[:,:39],axis=1))
    t = diff(a,b)
    um = first((np.linalg.norm((a[:,:39]-b[:,:39]).reshape(-1,13,3),axis=2)>=1e-6).any(1))
    effects = {}
    for (o,k),(x,y) in fields.items():
        effects[f'{o}{k}'] = [diff(a,x),diff(b,y)]
    earliest = min((v for pair in effects.values() for v in pair if v is not None),default=len(a))
    return dict(position=t,micron=um,field=effects,precedes=t is not None and t<earliest,
                micron_precedes=um is not None and um<earliest)


def read(seed,slot,group):
    root = (FIRST,SECOND)[slot-1]/'intact/paired'
    meta = json.loads((root/f'{seed}.json').read_text())
    with np.load(DEST/f'{seed}_{slot}_{group}.npz') as z:
        a,graph = z['trace'],str(z['graph'])
    fields = {}
    for r in meta['trials']:
        if r['group']!=group:
            continue
        o,k = r['odor'],r['sign']
        with np.load(root/f'seed{seed}'/f'{group}{o}_{k}.npz') as z:
            x = z['trace']
        if r['graph']!=graph or base.displacement_y_um(x)!=r['displacement_y_um']:
            raise ValueError('wrong graph or trajectory')
        fields[o,k] = x
    return a,fields


def report():
    rows = []
    for seed in range(6):
        for slot,order in enumerate(('AB','BA'),1):
            a,x = read(seed,slot,'A+')
            b,y = read(seed,3-slot,'B+')
            rows.append(dict(seed=seed,order=order,**compare(a,b,{key:(x[key],y[key]) for key in x})))
    return rows


if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('set PYTHONHASHSEED=0')
    if len(sys.argv)==3:
        worker(sys.argv[1],int(sys.argv[2]))
    else:
        DEST.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            exe = base.build(Path(tmp),counter=True,thin=True)
            def start(seed):
                subprocess.run([sys.executable,__file__,exe,str(seed)],check=True)
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(start,range(6)))
        rows = report()
        (DEST/'report.json').write_text(json.dumps(rows,indent=2))
        for r in rows:
            print(r)
