"""Intact B gradients after matched training and a plastic, sugar-free control."""
import os
import json
import shutil
import tempfile
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from matched_training import OUT,ix
from matched_omission import OMIT,load
from hjk_movement import prepare,components
from audit_first_heading import classify

DEST=OUT.parent/'matched_movement98'


def assess(rows):
    data={(r['seed'],r['order'],r['arm'],r['sign']):r['metrics']['center'] for r in rows}
    if len(data)!=72 or len(rows)!=72:
        raise ValueError('incomplete panel')
    out={}
    for arm in ('B+','A+','omit'):
        out[arm]=np.array([[data[s,o,arm,1]-data[s,o,arm,-1] for o in ('AB','BA')] for s in range(6)])
    for key,other in [('reciprocal_B','A+'),('reward_vs_blank','omit')]:
        out[key]=out['B+']-out[other]
    return {k:v.tolist() for k,v in out.items()}


def run(exe,folder,s):
    rows=[]
    load(OUT,s)
    load(OMIT,s)
    jobs=list(prepare(folder,s))
    assert len(jobs)==8
    for order,l in [('AB',1),('BA',2)]:
        for arm,graph in [('B+',OUT/f'{s}-{3-l}-B+.olb'),('A+',OUT/f'{s}-{l}-A+.olb'),
                          ('omit',OMIT/f'{s}-{l}-A+.olb')]:
            if arm=='omit':
                assert graph.read_bytes()==(OMIT/f'{s}-{3-l}-B+.olb').read_bytes()
            shutil.copyfile(graph,folder/'brain.olb')
            for k in (-1,1):
                raw=subprocess.check_output([exe,folder,'20000',str(k*ix.base.d.GRADIENT)])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                r=dict(seed=s,order=order,arm=arm,sign=k,graph=ix.base.digest(graph),
                       channels=ix.base.digest(folder/'brain.orn'),metrics=components(x),heading=classify(x,k))
                rows.append(r)
                np.savez_compressed(DEST/f'{s}-{order}-{arm}-{k}.npz',trace=x)
    (DEST/f'{s}.json').write_text(json.dumps(rows,indent=2))
    return rows


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=ix.base.build(root,counter=True,thin=True)
        with ThreadPoolExecutor(6) as pool:
            tasks=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                tasks.append(pool.submit(run,exe,folder,s))
            result=assess([r for task in tasks for r in task.result()])
    (DEST/'report.json').write_text(json.dumps(result,indent=2))
    print(result)
