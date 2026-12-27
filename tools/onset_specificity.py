"""B onset probe with order-preserving reward contrasts and a learning-off check."""
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from observe_bilateral import prepare
from indexed_signal import FIRST, SECOND, GRAPHS, base

ROOT=FIRST.parent
DEST=ROOT/'onset_specificity98'


def control(job):
    exe,work,s=job
    graph=base.ROOT/f'data/local/research98/seed{s}/brain.olb'
    digest=base.digest(graph)
    shutil.copyfile(graph,work/'brain.olb')
    folder=FIRST/'intact/learning_off'
    meta=json.loads((folder/f'{s}.json').read_text())
    assert set(meta['changed_weights'].values())=={0}
    assert {r['graph'] for r in meta['trials']}=={digest}
    assert {r['channels'] for r in meta['trials'] if r['odor']=='B'}=={base.digest(work/'brain.orn')}
    for k in (-1,1):
        raw=subprocess.check_output([exe,work,str(5000*k),'1000','3000'])
        x=np.frombuffer(raw,'<f8').reshape(3000,53)
        assert np.isfinite(x).all()
        for g in ('A+','B+'):
            with np.load(folder/f'seed{s}/{g}B_{k}.npz') as z:
                np.testing.assert_array_equal(x[:1000,:46],z['trace'][:1000])
        np.savez_compressed(DEST/f'{s}-{k}.npz',trace=x,graph=digest)
    print('control',s,flush=True)


def run_controls():
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        prepare(root)
        exe=base.build(root,counter=True,thin=True,driver='odor_onset')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(control,[(exe,root/f'seed{s}',s) for s in range(6)]))


def score():
    def load(folder,name,digest=None):
        with np.load(folder/f'{name}.npz') as z:
            if digest is not None:
                assert str(z['graph'])==digest
            return z['trace']

    def mirror(pair,n):
        return base.displacement_y_um(pair[1][:n])-base.displacement_y_um(pair[0][:n])

    out={}
    panel=np.empty((3,6,2,2))
    off=[]
    unpaired=[]
    for s in range(6):
        pair=[load(DEST,f'{s}-{k}') for k in (-1,1)]
        off.append([mirror(pair,3000),bool(np.any(pair[0][:,:39]!=pair[1][:,:39])),
                    bool(np.any(pair[0][:,46:51]!=pair[1][:,46:51]))])
        unpaired.append([mirror([load(FIRST/f'intact/unpaired/seed{s}',f'{g}B_{k}')
                                 for k in (-1,1)],20000) for g in ('A+','B+')])
        for j,source in enumerate((FIRST,SECOND)):
            for i,g in enumerate(('A+','B+')):
                tag=f'{s}-{j+1}-{g}'
                digest=base.digest(GRAPHS/f'{tag}.olb')
                x=[load(ROOT/'odor_onset98',f'{tag}-{k}',digest) for k in (-1,1)]
                y=[load(source/f'intact/paired/seed{s}',f'{g}B_{k}') for k in (-1,1)]
                for a,b in zip(x,y,strict=True):
                    np.testing.assert_array_equal(a[:1000,:46],b[:1000])
                panel[:,s,j,i]=mirror(x,3000),mirror(x,20000),mirror(y,20000)
    out['off']=off
    out['unpaired_static']=unpaired
    print('off',off)
    print('unpaired static BA-AB',np.diff(unpaired).mean())
    for label,p in zip(('short','onset','static','onset_minus_static'),[*panel,panel[1]-panel[2]],strict=True):
        a,b=p.transpose(2,1,0)
        ab,ba=b[1]-a[0],b[0]-a[1]
        first,second=b[0]-a[0],b[1]-a[1]
        d=(ab+ba)/2
        np.testing.assert_allclose(d,(first+second)/2,rtol=0,atol=1e-10)
        rows=dict(AB=ab,BA=ba,first=first,second=second,balanced=d,
                  omitted=(d.sum()-d)/5,A=a.mean(0),B=b.mean(0))
        out[label]={k:v.tolist() for k,v in rows.items()}
        print(label,'both orders',sum((ab>0)&(ba>0)),'both slots',sum((first>0)&(second>0)))
        for k,v in rows.items():
            print(k,np.round(v,3),round(v.mean(),3),sum(v>0))
    (DEST/'score.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    run_controls()
    score()
