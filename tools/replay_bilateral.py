"""Localize the first asymmetric motor stage without moving the body."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
from pdm_routes import ROOT, DEST, build, verify


def check_names(names):
    if len(names)!=460 or len(set(names))!=460:
        raise ValueError('missing actuators')
    for i,seg in enumerate('A1 A2 A3 A4 A5 A6 T1 T2 T3 A7'.split()):
        for j in range(i*46,i*46+23):
            if not names[j].startswith(f'a_{seg}_left_') or names[j].replace('_left_','_right_')!=names[j+23]:
                raise ValueError('mismatched actuator pair')


def run(exe,seed):
    folder=ROOT/f'data/local/research98/seed{seed}'
    if verify(folder)['seed']!=seed:
        raise ValueError('wrong bundle')
    check_names([e.get('name') for e in ET.parse(folder/'body.xml').find('actuator')][:460])
    for arm in ('01','11','00','10'):
        with np.load(DEST/f'{seed}_{arm}.npz') as z:
            x=z['x']
        raw=subprocess.check_output([exe,folder,*arm],input=x.tobytes())
        y=np.frombuffer(raw,np.float64).reshape(40000,24)
        np.testing.assert_array_equal(y[:,0],x[:,46]!=x[:,47])
        if not np.isfinite(y).all():
            raise ValueError('invalid output')
        np.savez_compressed(DEST/f'bilateral_{seed}_{arm}.npz',y=y)
        print(seed,arm,int(y[:,0].sum()),int(y[:,4:14].sum()),float(y[:,14:].max()),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),driver='replay_bilateral')
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda s:run(exe,s),range(6)))
