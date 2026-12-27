"""Classify all timing contrasts without a muscle change by descending channels."""
import json
from collections import Counter
import numpy as np
from balanced_dynamic import DEST,CACHE


def main():
    rows=json.loads((DEST/'motion_gap'/'order.json').read_text())
    indices=[]
    for name in ('dynamic','dynamic_gap_own'):
        with np.load(DEST/(name+'.npz')) as z:
            indices.append({tuple(map(int,r[:-1])):r[-1] for r in z['index']})
    counts=Counter()
    for r in rows:
        m,s,i,b,a=r['key']
        for j,t in enumerate(r['muscle'][2:]):
            if t!=20000: continue
            pair=[]
            for g,cache in enumerate((CACHE,DEST/'dynamic_gap')):
                name=indices[g][s,i,1+2*m+b,a,5+j]
                with np.load(cache/(name+'.npz')) as z:
                    pair.append(z['events'])
            diff=pair[0]!=pair[1]
            assert not diff[:,5:7].any()
            idx=np.flatnonzero(diff[:,:5].any(1))
            assert (idx[0] if idx.size else 20000)==r['neural'][2+j]
            channels=tuple(np.flatnonzero(diff[:,:5].any(0)).tolist())
            counts[m,s,channels,bool(diff[:,7:].any())]+=1
    assert sum(counts.values())==39
    print(counts)


if __name__=='__main__':
    main()
