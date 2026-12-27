"""Hold odor sequence fixed while changing which slot receives reward."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from indexed_memory_panel import base, DEST as FIRST, check
from score_preference_extension import summarize

DEST = FIRST.parent/'indexed_second98'


def contrasts(first,second,unpaired):
    def score(a,b):
        return base.d.memory_score({(g,o,k): data[g,o,k]
            for g,data in [('A+',a),('B+',b)] for o in 'AB' for k in (-1,1)})
    ab,ba = score(first,second),score(second,first)
    first_r = score(first,first)['reciprocal_um']
    second_r = score(second,second)['reciprocal_um']
    unpaired_r = score(unpaired,unpaired)['reciprocal_um']
    avg = (ab['reciprocal_um']+ba['reciprocal_um'])/2
    if not np.isclose(avg,(first_r+second_r)/2,atol=1e-10,rtol=0):
        raise ValueError('order identity fails')
    return dict(AB=ab['reciprocal_um'],BA=ba['reciprocal_um'],balanced=avg,
                second=second_r,second_gap=second_r+unpaired_r,
                A=(ab['A']+ba['A'])/2,B=(ab['B']+ba['B'])/2)


def read(seed):
    inputs = []
    matrices = []
    for root,kind in [(FIRST,'paired'),(DEST,'paired'),(FIRST,'unpaired')]:
        row = json.loads((root/'intact'/kind/f'{seed}.json').read_text())
        if root==FIRST:
            check(seed,kind)
        elif row.get('reward_slot')!=2 or row['step98']!=base.digest(base.d.STEP):
            raise ValueError('wrong reward slot or setting')
        if (row['seed'],row['condition'],row['arm'])!=(seed,kind,'intact'):
            raise ValueError('wrong identity')
        trials = row['trials']
        if base.checked(trials,kind)!=row['score']:
            raise ValueError('wrong score')
        inputs.append(base.check_inputs(trials))
        matrix = {}
        for t in trials:
            g,o,k = t['group'],t['odor'],t['sign']
            if root==DEST:
                with np.load(root/'intact'/kind/f'seed{seed}'/f'{g}{o}_{k}.npz') as saved:
                    x = saved['trace']
                    if x.shape!=(20000,46) or base.displacement_y_um(x)!=t['displacement_y_um']:
                        raise ValueError('wrong endpoint')
            matrix[g,o,k] = t['displacement_y_um']
        matrices.append(matrix)
    if not inputs[0]==inputs[1]==inputs[2]:
        raise ValueError('receptor mismatch')
    return contrasts(*matrices)


def worker(exe,seed):
    ref,ctx,labels = base.d.load_reference()
    base.d.cond._setup(base.ROOT/ref['fit'],base.d.ETA,da_threshold=base.d.THRESHOLD)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        base.run(exe,Path(tmp),ref,ctx,labels,'intact',seed,'paired',dest=DEST,
                 save_trace=True,second=True)


if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('use PYTHONHASHSEED=0')
    if len(sys.argv)==3:
        worker(sys.argv[1],int(sys.argv[2]))
    else:
        DEST.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            exe = base.build(Path(tmp),counter=True,thin=True)
            def start(seed):
                if not (DEST/'intact'/'paired'/f'{seed}.json').exists():
                    subprocess.run([sys.executable,__file__,exe,str(seed)],check=True)
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(start,range(6)))
        result = summarize({s:read(s) for s in range(6)},'paired')
        result['consistent'] = result['AB']['passed'] and result['BA']['passed']
        (DEST/'report.json').write_text(json.dumps(result,indent=2))
        print(result)
