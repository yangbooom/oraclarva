"""Factorial attribution on matched physical prefixes of the B restoration panel."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import tempfile
import subprocess
import numpy as np
from audit_hjk_chain import ROOT,MOTION
from motor_prefix import order

REPLAY=ROOT/'hjk_replay98'
CHANNELS=('steer','mdn','forward','pdm_cast','pdm_sez')


def driver(masks):
    if len(masks)!=32 or masks[0]!=2 or masks[-1]!=1 or not set(masks)<={1,2,3}:
        raise ValueError('invalid endpoint')
    for j,name in enumerate(CHANNELS):
        if all(v==(1 if m&(1<<j) else 2) for m,v in enumerate(masks)):
            return name
    return 'mixed'


def run(exe,r):
    s,slot,g,k=(r[key] for key in ('seed','slot','group','sign'))
    path=f'{s}-{slot}-{g}-{k}.npz'
    root=ROOT/('indexed_memory98' if slot==1 else 'indexed_second98')
    n=20000 if r['xyz'] is None else r['xyz']+1
    with np.load(root/f'intact/paired/seed{s}/{g}B_{k}.npz') as a,np.load(MOTION/path) as b,np.load(REPLAY/path) as z:
        if int(z['prefix_length'])!=n:
            raise ValueError('wrong replay length')
        if tuple(z['names'])!=('left','right','mdn','forward','pdm','cast_left','cast_right'):
            raise ValueError('invalid order')
        pair=np.stack([np.column_stack((x['trace'][:n],z[name][:n]))
                       for x,name in [(a,'original'),(b,'restored')]],axis=1)
    if pair.shape!=(n,2,53) or not np.isfinite(pair).all():
        raise ValueError('invalid trace')
    np.testing.assert_array_equal(pair[:,:,45],pair[:,:,51:].any(2))
    np.testing.assert_array_equal(pair[:-1,0,:39],pair[:-1,1,:39])
    diff=(pair[:,0,46:51]!=pair[:,1,46:51]).any(0)
    bits=[diff[:2].any(),*diff[2:],diff[4]]
    varying=sum(1<<j for j,v in enumerate(bits) if v)
    folder=order.ROOT/f'data/local/research98/seed{s}'
    out=subprocess.check_output([exe,folder,str(varying)],input=pair.tobytes())
    ctrl,thorax,abd,motor,xyz,*masks=map(int,out.split())
    if xyz!=(-1 if r['xyz'] is None else r['xyz']) or (xyz>=0 and not 0<=ctrl<=xyz):
        raise ValueError('bad prefix')
    label=driver(masks) if ctrl>=0 else None
    print(path,ctrl,xyz,label,flush=True)
    return dict(**r,controls=ctrl,thorax=thorax,abdomen=abd,motor=motor,driver=label,masks=masks,varying=varying)


def main():
    trials=json.loads((MOTION/'chain.json').read_text())['trials']
    assert len(trials)==len({tuple(r[k] for k in ('seed','slot','group','sign')) for r in trials})==48
    for s in range(6):
        assert order.verify(order.ROOT/f'data/local/research98/seed{s}')['seed']==s
    trials.sort(key=lambda r:(r['seed'],r['slot']))
    for r in trials:
        path=REPLAY/f"{r['seed']}-{r['slot']}-{r['group']}-{r['sign']}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory() as tmp:
        exe=order.build(Path(tmp),driver='motor_prefix')
        with ThreadPoolExecutor(2) as pool:
            rows=list(pool.map(lambda r:run(exe,r),trials))
    (MOTION/'prefix.json').write_text(json.dumps(rows,indent=2))
    print(Counter((r['driver'],r['cast'] is None) for r in rows))


if __name__=='__main__':
    main()
