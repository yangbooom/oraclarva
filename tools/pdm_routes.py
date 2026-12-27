"""Isolate the gate and axial branches without changing brain dynamics."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from check_native_research import ROOT, build, compare_trace, verify
from run_track_b import ROOT as RUNS

DEST=RUNS/'pdm_routes98'


def run(exe,job):
    s,g,h=job
    folder=ROOT/f'data/local/research98/seed{s}'
    if verify(folder)['seed']!=s or (folder/'axial.bridge').read_text().splitlines()[2].split()[0]!='43':
        raise ValueError('invalid seed or SEZ')
    raw=subprocess.check_output([exe,folder,str(g),str(h)])
    x=np.frombuffer(raw,np.float64).reshape(40000,54)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite')
    np.testing.assert_array_equal(x[:,45],x[:,51:53].any(1))
    if g and h:
        with np.load(RUNS/f'crawl_v98/seed{s}.npz') as ref:
            result=compare_trace(x[:,:46],ref)
            if not result['exact']:
                raise ValueError(result)
    np.savez_compressed(DEST/f'{s}_{g}{h}.npz',x=x)
    print(s,g,h,'verified',flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    jobs=[(s,g,h) for g,h in [(1,1),(0,1),(1,0),(0,0)] for s in range(6)]
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),driver='research_pdm_routes')
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda job:run(exe,job),jobs))
