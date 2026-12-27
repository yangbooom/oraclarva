"""When can the gradient direction first influence the physical turn?"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np
from audit_first_heading import classify
from hjk_prefix import ROOT,REPLAY,MOTION,order,driver


def first(mask):
    hits=np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def timing(t,u):
    if u is None:
        return 'no_turn'
    if t is None or t<0:
        return 'absent'
    return 'before' if t<u else 'same' if t==u else 'after'


def run(exe,key):
    s,slot,g=key
    folder=order.ROOT/f'data/local/research98/seed{s}'
    root=ROOT/('indexed_memory98' if slot==1 else 'indexed_second98')
    rows=[]
    headings=[]
    for sign in (-1,1):
        with np.load(root/f'intact/paired/seed{s}/{g}B_{sign}.npz') as z,np.load(REPLAY/f'{s}-{slot}-{g}-{sign}.npz') as b:
            x=z['trace']
            h=b['original']
            np.testing.assert_array_equal(x[:,45],h[:,5:].any(1))
            rows.append(np.column_stack((x,h)))
            headings.append(classify(x,sign))
    a,b=rows
    diff=a!=b
    xyz=first(diff[:,:39].any(1))
    n=20000 if xyz is None else xyz+1
    pair=np.stack(rows,axis=1)[:n]
    raw=subprocess.check_output([exe,folder,'31'],input=pair.tobytes())
    ctrl,thorax,abd,motor,end,*masks=map(int,raw.split())
    if end!=(-1 if xyz is None else xyz) or (end>=0 and not 0<=ctrl<=end):
        raise ValueError('bad endpoint')
    label=driver(masks) if ctrl>=0 else None
    turn=min((h['ms5']-1 for h in headings if h['ms5'] is not None),default=None)
    cast=first(a[:,45].astype(bool)|b[:,45].astype(bool))
    dn=first(diff[:,46:51].any(1))
    return dict(seed=s,slot=slot,group=g,xyz=xyz,ctrl=ctrl,driver=label,turn=turn,cast=cast,
                dn=dn,channels=[first(diff[:,j]) for j in range(46,53)],headings=headings,
                timing={k:timing(t,turn) for k,t in [('dn',dn),('ctrl',ctrl),('cast',cast)]},masks=masks)


if __name__=='__main__':
    keys=[(s,slot,g) for s in range(6) for slot in (1,2) for g in ('A+','B+')]
    for s in range(6):
        assert order.verify(order.ROOT/f'data/local/research98/seed{s}')['seed']==s
    with tempfile.TemporaryDirectory() as tmp:
        exe=order.build(Path(tmp),driver='motor_prefix')
        with ThreadPoolExecutor(3) as pool:
            rows=list(pool.map(lambda k:run(exe,k),keys))
    (MOTION/'mirror_prefix.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(*(r[k] for k in ('seed','slot','group','dn','ctrl','driver','cast','turn')), [h['first5'] for h in r['headings']])
    for k in ('dn','ctrl','cast'):
        print(k,Counter(r['timing'][k] for r in rows))
