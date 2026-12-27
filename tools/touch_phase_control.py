"""Diagnostic late-onset brain shams with and without shared stimulus draws."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from touch_phase import DEST, build, cases_for_touch


def run(exe, job):
    case, mode = job
    folder,seed,stimulus,_,_ = case
    raw = subprocess.check_output([exe,folder,mode],input=stimulus)
    trace = np.frombuffer(raw,np.float64).reshape(40000,46)
    if not np.isfinite(trace).all():
        raise ValueError('nonfinite trace')
    with np.load(DEST/f'{seed}.npz') as z:
        np.testing.assert_array_equal(trace[:14500],z['trace'][:14500])
    np.savez_compressed(DEST/f'{mode}_{seed}.npz',trace=trace)
    print(seed,mode,flush=True)


if __name__=='__main__':
    cases = cases_for_touch()
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp),driver='research_touch_sham')
        jobs = [(case,mode) for case in cases for mode in ('late','late-cord')]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda job:run(exe,job),jobs))
