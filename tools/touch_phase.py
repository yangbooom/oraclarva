"""Shift only the diagnostic onset by half the nominal crawl period."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from touch_reignition import DEST as REF, DT, build, cases_for_touch

DEST = REF.parent/'touch_phase98'


def run(exe, case):
    folder, seed, stimulus, _, _ = case
    raw = subprocess.check_output([exe, folder, 'late'], input=stimulus)
    a = np.frombuffer(raw, DT).reshape(40000)
    np.testing.assert_array_equal(a['trace'][:,39:45], a['events'][:,13:19])
    with np.load(REF/f'{seed}_original.npz') as z:
        for key in ('trace','events'):
            np.testing.assert_array_equal(a[key][:12000],z[key][:12000])
    np.savez_compressed(DEST/f'{seed}.npz',trace=a['trace'],events=a['events'])
    print(seed,'matched',flush=True)


if __name__=='__main__':
    cases = cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp),driver='research_reignition')
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda case:run(exe,case),cases))
