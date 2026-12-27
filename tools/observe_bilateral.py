"""Extend the frozen first-slot B+ retrieval, preserving its original 20 s endpoint."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from indexed_signal import FIRST, GRAPHS, base, setup, learned

DEST=FIRST.parent/'bilateral_recovery98'


def prepare(root):
    d=base.d
    ref,ctx,labels=d.load_reference()
    setup(ref['fit'],ref['parameters'])
    ids=learned.cond._S['odor_b']
    left,right=(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
    channels=base.SimpleNamespace(state=dict(odor_left=left,odor_right=right),groups=ctx.groups)
    for seed in range(6):
        work=root/f'seed{seed}'
        work.mkdir()
        source=base.ROOT/f'data/local/research98/seed{seed}'
        spec=base.verify(source)
        if spec['seed']!=seed:
            raise ValueError('seed mismatch')
        for name in spec['files']:
            if name not in ('brain.olb','brain.orn'):
                shutil.copyfile(source/name,work/name)
        shutil.copyfile(GRAPHS/f'{seed}-1-B+.olb',work/'brain.olb')
        base.export_channels(work/'brain.orn',channels,d.crawl.nav.steering_groups(ctx),ref['parameters'],seed)
        meta=json.loads((FIRST/'intact/paired'/f'{seed}.json').read_text())
        trials=[r for r in meta['trials'] if r['group']=='B+' and r['odor']=='B']
        if sorted(r['sign'] for r in trials)!=[-1,1]:
            raise ValueError('missing gradient')
        for r in trials:
            if r['graph']!=base.digest(work/'brain.olb') or r['channels']!=base.digest(work/'brain.orn'):
                raise ValueError('wrong graph or receptors')


def run(job):
    root,exe,s,k=job
    work=root/f'seed{s}'
    dest=DEST/f'{s}_{k}.npz'
    if dest.exists():
        with np.load(dest) as z:
            x=z['trace']
    else:
        raw=subprocess.check_output([exe,work,str(k*5000)])
        x=np.frombuffer(raw,np.float64).reshape(120000,58)
    if x.shape!=(120000,58) or not np.isfinite(x).all() or (x[:,46:]<0).any() or (x[:,46:]>1).any():
        raise ValueError('invalid muscle trace')
    with np.load(FIRST/'intact/paired'/f'seed{s}'/f'B+B_{k}.npz') as z:
        np.testing.assert_array_equal(x[:20000,:46],z['trace'])
    if not dest.exists():
        tmp=work/f'out{k}.npz'
        np.savez_compressed(tmp,trace=x)
        tmp.replace(dest)
    print(s,k,'verified',flush=True)


if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('set PYTHONHASHSEED=0')
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        exe=base.build(root,driver='observe_bilateral',counter=True,thin=True)
        prepare(root)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(run,[(root,exe,s,k) for k in (1,-1) for s in range(6)]))
