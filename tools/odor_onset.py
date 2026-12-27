"""Matched B probe after one adaptation time constant of common background."""
import json
import os
import shutil
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from hjk_movement import prepare,ix
from audit_first_heading import ROOT,classify

DEST=ROOT/'odor_onset98'


def run(job):
    exe,folder,s,items=job
    for root,slot,g,_,t,_ in items:
        sign=t['sign']
        graph=ix.GRAPHS/f'{s}-{slot}-{g}.olb'
        if ix.base.digest(graph)!=t['graph']:
            raise ValueError('mismatched trained graph')
        shutil.copyfile(graph,folder/'brain.olb')
        with np.load(ROOT/f'uniform_order98/{s}_{slot}_{g}.npz') as z:
            uniform=z['trace'][:1000]
            assert str(z['graph'])==t['graph']
        path=DEST/f'{s}-{slot}-{g}-{sign}.npz'
        if not path.exists():
            buf=subprocess.check_output([exe,folder,str(sign*ix.base.d.GRADIENT),'1000'])
            x=np.frombuffer(buf,np.float64).reshape(20000,53)
            np.testing.assert_array_equal(x[:1000,:46],uniform)
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
            with tempfile.NamedTemporaryFile(dir=DEST,delete=False) as f:
                np.savez_compressed(f,trace=x,graph=t['graph'],onset=1000)
            Path(f.name).replace(path)
        print(path.name,flush=True)


def report():
    rows=[]
    for s in range(6):
        for slot,root in enumerate((ix.FIRST,ix.SECOND),1):
            for g in ('A+','B+'):
                for sign in (-1,1):
                    with np.load(DEST/f'{s}-{slot}-{g}-{sign}.npz') as z:
                        assert int(z['onset'])==1000 and str(z['graph'])==ix.base.digest(ix.GRAPHS/f'{s}-{slot}-{g}.olb')
                        x=z['trace']
                    with np.load(root/f'intact/paired/seed{s}/{g}B_{sign}.npz') as z:
                        old=z['trace']
                    np.testing.assert_array_equal(x[:1000,:46],old[:1000])
                    rows.append(dict(seed=s,slot=slot,group=g,sign=sign,
                                     onset=classify(x[:,:46],sign),baseline=classify(old,sign)))
    for mode in ('baseline','onset'):
        turns=np.array([r[mode]['first5'] for r in rows]).reshape(6,2,2,2)
        y=np.array([r[mode]['y_um']*r['sign'] for r in rows]).reshape(6,2,2,2)
        scores=np.diff(y.sum(3).mean(1),axis=1).ravel()
        print(mode,'both high, both low, missing',int((turns==1).all(3).sum()),int((turns==-1).all(3).sum()),
              int((turns==0).any(3).sum()),'B contrast',scores,scores.mean())
    (DEST/'report.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        work=Path(tmp)
        exe=ix.base.build(work,counter=True,thin=True,driver='odor_onset')
        jobs=[]
        for s in range(6):
            folder=work/str(s)
            folder.mkdir()
            jobs.append((exe,folder,s,list(prepare(folder,s))))
        with ThreadPoolExecutor(int(os.environ.get('ONSET_WORKERS','3'))) as pool:
            list(pool.map(run,jobs))
    report()
