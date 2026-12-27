"""Post-onset PDM to cast transmission ablation. Retain PDM to SEZ."""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from touch_phase import REF, build, cases_for_touch
from touch_sham import DEST as SHAM

DEST = REF.parent/'touch_gate98'


def original(s,mode):
    path = REF/f'{s}_original.npz' if mode=='full' else SHAM/f'{s}.npz'
    with np.load(path) as z:
        return z['trace']


def run(exe,job):
    (folder,s,stimulus,_,_),mode=job
    raw=subprocess.check_output([exe,folder,mode],input=stimulus)
    a=np.frombuffer(raw,np.float64).reshape(40000,53)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite recording')
    np.testing.assert_array_equal(a[:12000,:46],original(s,mode)[:12000])
    np.testing.assert_array_equal(a[:,45],a[:,51:].any(1))
    np.savez_compressed(DEST/f'{s}_{mode}.npz',trace=a[:,:46],timing=a[:,46:])
    print(s,mode,'matched',flush=True)


if __name__=='__main__':
    cases=cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),driver='research_touch_gate')
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda job:run(exe,job),[(c,m) for c in cases for m in ('full','sham')]))
