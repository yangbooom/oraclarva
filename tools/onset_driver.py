"""Factorial attribution for the first 3 s of the field-onset protocols."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np
from hjk_prefix import ROOT,order,driver


def analyze(folder,exe):
    rows=json.loads((folder/'short.json').read_text())
    assert len(rows)==24
    for r in rows:
        s,slot,g=(r[k] for k in ('seed','slot','group'))
        if r['xyz'] is None:
            r['driver']=None
            continue
        pair=[]
        for sign in (-1,1):
            with np.load(folder/f'{s}-{slot}-{g}-{sign}.npz') as z:
                pair.append(z['trace'][:r['xyz']+1])
        body=order.ROOT/f'data/local/research98/seed{s}'
        out=subprocess.check_output([exe,body,'31'],input=np.stack(pair,axis=1).tobytes())
        ctrl,thorax,abd,motor,end,*masks=map(int,out.split())
        assert end==r['xyz'] and 0<=ctrl<=end
        r.update(ctrl=ctrl,thorax=thorax,abd=abd,motor=motor,driver=driver(masks),masks=masks)
    print(Counter(r['driver'] for r in rows))
    for r in rows:
        if r['turn'] is not None:
            print(r['seed'],r['slot'],r['group'],r['driver'],[x['first5'] for x in r['trials']])
    (folder/'short_driver.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--weak',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe=order.build(Path(tmp),driver='motor_prefix')
        analyze(ROOT/('weak_onset98' if args.weak else 'odor_onset98'),exe)
