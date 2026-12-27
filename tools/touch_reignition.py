"""Matched replay with only the A6 recovery to axial MDN synapse removed."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import shutil

import numpy as np
from touch_sham import OUT, build, cases_for_touch

DEST = OUT.parent/'touch_reignition98'
DT = np.dtype([('trace','<f8',(46,)),('events','u1',(344,))])


def lesion(text):
    rows = text.splitlines(keepends=True)
    [edge] = [r for r in rows if r.split()[:3]==['synapse','11','2']]
    if edge.split()[3:]!=['1.8e-09','excitatory','2000']:
        raise ValueError('unexpected connection')
    rows.remove(edge)
    return ''.join(rows)


def run(exe, root, case):
    folder, s, stimulus, ref, _ = case
    target = root/f'seed{s}'
    shutil.copytree(folder,target)
    (target/'axial').write_text(lesion((folder/'axial').read_text()))
    for label,path in [('original',folder),('cut',target)]:
        raw = subprocess.check_output([exe,path],input=stimulus)
        a = np.frombuffer(raw,DT).reshape(40000)
        np.testing.assert_array_equal(a['trace'][:,39:45],a['events'][:,13:19])
        np.savez_compressed(DEST/f'{s}_{label}.npz',trace=a['trace'],events=a['events'])
        print(s,label,np.flatnonzero(a['events'][:,11]),flush=True)


if __name__=='__main__':
    cases = cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = build(root,driver='research_reignition')
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda case:run(exe,root,case),cases))
