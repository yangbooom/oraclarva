"""Uniform replay until the first differing muscle command."""
from hjk_prefix import ROOT,REPLAY,MOTION,driver,order
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import subprocess
import tempfile


def run(exe,key):
    s,slot,g=key
    with np.load(ROOT/f'uniform_order98/{s}_{slot}_{g}.npz') as z:
        trace=z['trace']
    with np.load(REPLAY/f'{s}-{slot}-{g}-0.npz') as z:
        np.testing.assert_array_equal(z['concentration'],.5)
        pair=np.stack([np.column_stack((trace,z[k])) for k in ('original','restored')],axis=1)
    assert pair.shape==(20000,2,53) and np.isfinite(pair).all()
    np.testing.assert_array_equal(trace[:,45],pair[:,0,51:].any(1))
    folder=order.ROOT/f'data/local/research98/seed{s}'
    raw=subprocess.check_output([exe,folder,'31','blank'],input=pair.tobytes())
    ctrl,thorax,abd,motor,xyz,*masks=map(int,raw.split())
    assert xyz==-1
    return dict(seed=s,slot=slot,group=g,controls=ctrl,driver=driver(masks) if ctrl>=0 else None,
                thorax=thorax,abdomen=abd,motor=motor,masks=masks)


if __name__=='__main__':
    trials=json.loads((MOTION/'prefix.json').read_text())
    keys=[(s,slot,g) for s in range(6) for slot in (1,2) for g in ('A+','B+')]
    for s in range(6):
        assert order.verify(order.ROOT/f'data/local/research98/seed{s}')['seed']==s
    with tempfile.TemporaryDirectory() as tmp:
        exe=order.build(Path(tmp),driver='motor_prefix')
        with ThreadPoolExecutor(4) as pool:
            rows=list(pool.map(lambda k:run(exe,k),keys))
    for key,r in zip(keys,rows):
        pair=[x for x in trials if (x['seed'],x['slot'],x['group'])==key]
        assert sorted(x['sign'] for x in pair)==[-1,1]
        print(*key,*[(x['controls'],x['driver']) for x in (r,*pair)])
    (MOTION/'blank_prefix.json').write_text(json.dumps(rows,indent=2))
