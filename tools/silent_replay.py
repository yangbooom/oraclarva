"""Inspect silent timing differences without modifying any neural drive."""
import json
import tempfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np


def parse(raw):
    raw,_,timing=raw.partition(b'|')
    values=list(map(int,timing.split()))
    if len(values)%2:
        raise ValueError('partial timing')
    gate,steer,cast,peak,margin,axial,thorax,*cells=raw.split()
    if len(cells)%2 or (int(steer) and float(margin)<0):
        raise ValueError('invalid replay')
    return dict(timing=list(zip(values[::2],values[1::2])),gate=int(gate),steer=int(steer),cast=int(cast),peak=float(peak),
                margin=float(margin) if int(steer) else None,axial=int(axial),thorax=int(thorax),
                cells=dict(zip(map(int,cells[::2]),map(int,cells[1::2]))))


def main(root):
    from balanced_dynamic import DEST,CACHE,OUT,ix
    exe=ix.base.build(root,driver='gradient_silent')
    rows=json.loads((DEST/'motion_gap'/'order.json').read_text())
    indices=[]
    for name in ('dynamic','dynamic_gap_own'):
        with np.load(DEST/(name+'.npz')) as z:
            indices.append({tuple(map(int,r[:-1])):r[-1] for r in z['index']})
    keys=[(*r['key'],j) for r in rows for j in range(2)
          if r['neural'][2+j]<20000 and r['muscle'][2+j]==20000]
    assert len(keys)==14
    def run(key):
        m,s,i,b,a,j=key
        x=np.empty((20000,2,53))
        for g,cache in enumerate((CACHE,DEST/'dynamic_gap')):
            name=indices[g][s,i,1+2*m+b,a,5+j]
            folder=DEST/'motion_gap' if g else OUT
            with np.load(cache/(name+'.npz')) as z,np.load(folder/('-'.join(map(str,key))+'.npz')) as p:
                assert p['gy']==5000*(2*j-1) and p['graph']==z['graph'] and p['channels']==z['channels']
                x[:,g,:46]=p['trace']
                x[:,g,46:]=z['events'][:,:7]
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        edges=[line.split() for line in (base/'axial').read_text().splitlines() if line.startswith('synapse ')]
        assert sorted((int(e[1]),int(e[2]),int(e[5])) for e in edges
                      if e[2] in ('17','18') and e[4]=='excitatory')==[(0,18,0),(9,17,570),(10,18,600)]
        return dict(key=key,**parse(subprocess.check_output([exe,base],input=x.tobytes())))
    with ThreadPoolExecutor(4) as pool:
        result=list(pool.map(run,keys))
    for r in result:
        assert len(r['timing'])==r['cells'].get(43,0)
    print([(r['key'][:2],r['timing']) for r in result if r['timing']])
    (DEST/'motion_gap'/'silent.json').write_text(json.dumps(result,indent=2))
    for k in ('gate','steer','cast','axial','thorax','cells'):
        print(k,sum(bool(r[k]) for r in result))
    print(Counter(i for r in result for i in r['cells']))
    print([(r['key'][:2],round(r['peak'],4),round(r['margin'],4) if r['margin'] is not None else None) for r in result])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
