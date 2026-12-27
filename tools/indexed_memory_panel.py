"""Equal-duration associative controls with coupled sensory draws."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import native_memory_panel as base

DEST = base.DEST.parent/'indexed_memory98'


def check(seed, kind):
    def read(root):
        return json.loads((root/'intact'/kind/f'{seed}.json').read_text())
    old, new = read(base.DEST), read(DEST)
    for key in ('arm','condition','seed','step98','fit','changed_weights'):
        if old[key]!=new[key]:
            raise ValueError(f'mismatched {key}')
    def inputs(data):
        return {(r['group'],r['odor'],r['sign']):(r['graph'],r['channels']) for r in data['trials']}
    if len(inputs(old))!=8 or inputs(old)!=inputs(new):
        raise ValueError('different graphs or sensory channels')


def worker(exe, seed):
    d = base.d
    ref,ctx,labels = d.load_reference()
    d.cond._setup(base.ROOT/ref['fit'],d.ETA,da_threshold=d.THRESHOLD)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        for kind in d.MEMORY_CONDITIONS:
            if not (DEST/'intact'/kind/f'{seed}.json').exists():
                base.run(exe,Path(tmp),ref,ctx,labels,'intact',seed,kind,dest=DEST,save_trace=True)
            check(seed,kind)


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
                subprocess.run([sys.executable,__file__,exe,str(seed)],check=True)
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(start,range(6)))
        print(json.dumps(base.report('intact',DEST)))
