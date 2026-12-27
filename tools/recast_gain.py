"""Paired fixed-window and pre-recast PDM gate contrasts."""
import json
import numpy as np
from recast_noise import DEST,FIRST,base,order


def gate(events):
    z=0.
    trace=[]
    decay=np.exp(-.001/.5)
    for c in events:
        z=decay*z+c
        trace.append(z*8.)  # pA per detector
    return np.array(trace)


def measure(traces):
    starts=[np.flatnonzero(x[:,5:].any(1)) for x in traces]
    start=int(starts[0][0])+1
    if any(int(t[0])+1!=start for t in starts) or start+1000>20000:
        raise ValueError('misaligned or truncated first cast')
    stop=min([start+1000]+[int(t[1]) for t in starts if len(t)>1])
    if stop<=start:
        raise ValueError('empty pre-event window')
    g=np.stack([gate(x[:start+1000,4]) for x in traces])
    np.testing.assert_array_equal(g[:,:start],np.broadcast_to(g[0,:start],(3,start)))
    result={'ms':stop-start}
    for name,end in [('fixed',start+1000),('pre',stop)]:
        low,blank,high=g[:,start:end].mean(1)
        result[name]=[float(low-blank),float(blank-high),float(low-high)]
    return result


def main():
    rows=json.loads((DEST/'noise.json').read_text())
    for r in rows:
        s,l,g=(r[k] for k in ('seed','slot','group'))
        row,=[x for x in json.loads((FIRST.parent/'hjk_movement98/after_sweep.json').read_text())
              if (x['seed'],x['slot'],x['group'])==(s,l,g)]
        params=(base.ROOT/f'data/local/research98/seed{s}/cast').read_text().splitlines()[4]
        assert list(map(float,params.split()[:5]))==[.5,8e-12,1.,8e-12,0.]
        traces=[]
        for k in (-row['side'],0,row['side']):
            with np.load(FIRST.parent/f'hjk_replay98/{s}-{l}-{g}-{k}.npz') as z:
                traces.append(z['original'])
        r.update(measure(traces))
        r['uniform_before_high']=order(r['uniform']['tick'],r['high']['tick'])
    for key in ('fixed','pre'):
        x=np.array([r[key] for r in rows])
        print(key,'mean',x.mean(0),'positive',(x>0).sum(0),'seeds')
        print(np.stack([np.mean([r[key] for r in rows if r['seed']==s],axis=0) for s in range(5)]))
    print('pre ms',min(r['ms'] for r in rows),max(r['ms'] for r in rows))
    (DEST/'gain.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
