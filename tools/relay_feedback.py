"""Reciprocal sensory replay separates graph and trajectory contributions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import subprocess
import os
import json
import numpy as np
from check_relay_movement import DEST as MOVEMENT,ix
from hjk_movement import prepare
from audit_movement_exposure import concentrations

DEST=MOVEMENT.parent/'relay_feedback98'


def decompose(matrix):
    # rows are sensory trajectories (original, cut), columns are neural graphs
    a,b=matrix[0]
    c,d=matrix[1]
    graph=((b-a)+(d-c))/2
    path=((c-a)+(d-b))/2
    np.testing.assert_array_equal(graph+path,d-a)
    return np.stack([d-a,graph,path,d-c-b+a])


def run(exe,folder,s,job):
    root,l,g,n,t,target=job
    k=t['sign']
    tag=f'{s}-{l}-{g}-{k}'
    orig=ix.GRAPHS/f'{s}-{l}-{g}.olb'
    record,=[r for r in json.loads((MOVEMENT/f'{s}.json').read_text())
             if (r['slot'],r['group'],r['sign'])==(l,g,k)]
    assert n==4 and ix.base.digest(target)==record['graph']
    width=float((folder/'body.params').read_text().split()[21])/1000
    def replay(c):
        raw=subprocess.check_output([exe,folder,orig,target],input=c.tobytes())
        x=np.frombuffer(raw,np.int64).reshape(20000,2,9)
        assert x.min()>=0
        return x
    with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz') as z:
        a=z['trace']
    with np.load(MOVEMENT/f'{tag}.npz') as z:
        b=z['trace']
    ca,cb=[concentrations(y,k,width) for y in (a,b)]
    x=replay(ca)
    y=x if np.array_equal(ca,cb) else replay(cb)
    np.testing.assert_array_equal(x[:,0,5:7].any(1),a[:,45])
    np.testing.assert_array_equal(y[:,1,5:7].any(1),b[:,45])
    with np.load(DEST.parent/'hjk_replay98'/f'{tag}.npz') as z:
        np.testing.assert_array_equal(x[:,0,:7],z['original'])
        np.testing.assert_array_equal(x[:,0,7:],z['mbon'][:,0])
    stop=record['first_ms']
    end=len(a) if stop is None else stop+1
    np.testing.assert_array_equal(x[:end],y[:end])
    np.savez_compressed(DEST/f'{tag}.npz',original_path=x,cut_path=y)
    return decompose(np.stack([x.sum(0),y.sum(0)])).tolist()


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    DEST.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
            '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
            ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','hjk_sensory_replay')),
            '-o',exe],check=True)
        pending={}
        with ThreadPoolExecutor(3) as pool:
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                jobs=list(prepare(folder,s,cut_forward=True))
                state=ix.learned.cond._S
                with (folder/'mbon.txt').open('w') as f:
                    for key in ('app_local','av_local'):
                        ids=state['mbon'][state[key]]
                        print(len(ids),*ids,file=f)
                for job in jobs:
                    tag=f'{s}-{job[1]}-{job[2]}-{job[4]["sign"]}'
                    pending[tag]=pool.submit(run,exe,folder,s,job)
            rows={k:v.result() for k,v in pending.items()}
    assert len(rows)==48
    (DEST/'effects.json').write_text(json.dumps(rows))
