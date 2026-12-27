"""Screen for within-trial matched A6-to-A6 cycles before collecting muscle data."""
from collections import Counter
import json
import numpy as np
from audit_turn_transfer import angle,arc_point,wrap,head_sweeps
from cross_indexed_order import FIRST, DEST as SECOND


def cycles(spikes):
    for lo,hi in zip(spikes[0],spikes[0][1:]):
        interior=[x[(x>lo)&(x<hi)] for x in spikes[1:]]
        if all(len(x)==1 for x in interior) and np.all(np.diff([x[0] for x in interior])>0):
            yield int(lo),int(hi)


def classify(intervals,windows):
    ranks=Counter()
    counts=Counter()
    for a,b in intervals:
        if any(lo<b and hi>a for lo,hi in windows):
            counts['overlap']+=1
            continue
        preceding=[hi for lo,hi in windows if hi<=a]
        if not preceding:
            counts['control']+=1
            continue
        end=max(preceding)
        ranks[end]+=1
        counts[{1:'first',2:'second'}.get(ranks[end],'control')]+=1
    return counts


def measure(trace):
    xy=trace[::10,:39].reshape(-1,13,3)[:,:,:2]
    bend=wrap(angle(xy[:,0]-arc_point(xy,.25))-angle(arc_point(xy,.5)-xy[:,-1]))
    windows=[(10*a,10*b) for a,b,_ in head_sweeps(bend,start_deg=40)]
    spikes=[np.flatnonzero(trace[:,38+i]) for i in range(6,0,-1)]
    return dict(sweeps=len(windows),**classify(cycles(spikes),windows))


if __name__=='__main__':
    records=[]
    for slot,root in enumerate((FIRST,SECOND),1):
        for seed in range(6):
            for g in ('A+','B+'):
                for sign in (-1,1):
                    with np.load(root/'intact/paired'/f'seed{seed}'/f'{g}B_{sign}.npz') as z:
                        records.append(dict(seed=seed,slot=slot,group=g,sign=sign,**measure(z['trace'])))
    (SECOND/'post_sweep_counts.json').write_text(json.dumps(records,indent=2))
    for name in ('first','second','control','overlap'):
        print(name,sum(r.get(name,0) for r in records),
              [r['seed'] for r in records if r.get(name) and r.get('control')])
