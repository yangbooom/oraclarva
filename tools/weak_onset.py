"""Short closed-loop assay for an initial 150 Hz lateral odor step."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import numpy as np
import shutil
import subprocess
import tempfile
from observe_bilateral import prepare
from indexed_signal import GRAPHS,base
from odor_onset import DEST as STRONG

DEST=STRONG.parent/'weak_onset98'


def run(job):
    exe,root,s=job
    folder=root/f'seed{s}'
    width=float((folder/'body.params').read_text().split()[21])/1000
    slope=150./48000./width
    for slot in (1,2):
        for g in ('A+','B+'):
            tag=f'{s}-{slot}-{g}'
            graph=GRAPHS/f'{tag}.olb'
            shutil.copyfile(graph,folder/'brain.olb')
            with np.load(STRONG.parent/f'uniform_order98/{s}_{slot}_{g}.npz') as z:
                assert str(z['graph'])==base.digest(graph)
                ref=z['trace'][:1000]
            for sign in (-1,1):
                raw=subprocess.check_output([exe,folder,str(sign*slope),'1000','3000'])
                x=np.frombuffer(raw,np.float64).reshape(3000,53)
                assert np.isfinite(x).all()
                np.testing.assert_array_equal(x[:1000,:46],ref)
                np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
                np.savez_compressed(DEST/f'{tag}-{sign}.npz',trace=x,slope=slope,graph=base.digest(graph))
            print(tag,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        prepare(root)
        exe=base.build(root,counter=True,thin=True,driver='odor_onset')
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run,[(exe,root,s) for s in range(6)]))
