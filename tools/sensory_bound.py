"""Conservative first-spike exclusion for fixed brain trains, resting local cells."""
import json
import tempfile
from pathlib import Path
import numpy as np
from local_replay import build,replay,context,SOURCE,TARGETS,DEST

SENSORY=['6195521','8234536','10562191','13671419']


def closure(peak,edges,sources):
    """Only cells not yet admitted require a valid *pre-first-spike* peak."""
    active=peak>=7.-1e-9
    active[sources]=True
    while True:
        upper=peak.copy()
        for a,b,w in edges:
            if active[a]:
                upper[b]+=max(w,0.)
        new=(upper>=7.-1e-9)&~active
        if not new.any():
            return active,upper
        active|=new


def impulse_bound(relaxed=False):
    """At most one event per disjoint 23-tick age bin before first spike."""
    a,b=.995,np.exp(-.02)
    length=23*200
    age=np.arange(1,length+1)
    h=.005*(a**age-b**age)/(a-b)
    # Bound remaining ages even if an event arrived on every tick.
    tail=.005*a**(length+1)/((a-b)*(1-a))
    if relaxed:
        return float(h.reshape(-1,23).max(axis=1).sum()+tail+1e-12)
    # Best response using the first i ages. Either skip age i or
    # select it and exclude the preceding 22 ages.
    best=np.zeros(length+1)
    for i,v in enumerate(h,1):
        best[i]=max(best[i-1],v+best[max(0,i-23)])
    return float(best[-1]+tail+1e-12)


def main(relaxed=False):
    ctx=context()
    brain=ctx.state['base'].index
    graph=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in graph['neurons']}
    ids=TARGETS+sorted(set(cells)-set(brain)-set(TARGETS))
    idx={k:i for i,k in enumerate(ids)}
    sources=[idx[k] for k in SENSORY]
    assert len(ids)==1947 and all(cells[k]['fast_sign']==1 for k in SENSORY)
    local=[]
    external=[]
    # 22 suppressed ticks after a spike. Before the first postsynaptic
    # spike g decays every tick and v is a convex average of g and rest.
    cap=ctx.fit.W_BASE*impulse_bound(relaxed)
    for e in graph['edges']:
        a,b=e['pre'],e['post']
        if b not in idx:
            continue
        n=sum(e['contacts_by_confidence'])
        if a in brain:
            external.append((brain[a],idx[b],n*ctx.fit.W_BASE*ctx.scale[brain[a]]))
        else:
            local.append((idx[a],idx[b],n*cap,cells[a]['fast_sign']))
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'replay'
        build(exe)
        for seed in range(6):
            signs=ctx.network(seed).signs
            edges=[(a,b,w*signs[a]) for a,b,w in external]
            _,peak=replay(exe,len(ids),edges,np.load(DEST/f'brain_ticks_{seed}.npy'))
            np.save(DEST/f"external_peak_{seed}.npy",peak)
            for mode in ('direct','known','unknown_positive'):
                positive=[(a,b,w) for a,b,w,sign in local if
                          (a in sources if mode=='direct' else (sign or int(mode=='unknown_positive'))>0)]
                for enabled in (False,True):
                    active,upper=closure(peak,positive,sources if enabled else [])
                    rows.append(dict(seed=seed,mode=mode,sensory=enabled,possible=int(active.sum()),
                                     admitted=np.flatnonzero(active[:12]).tolist(),
                                     pre_first_bound=[None if active[i] else float(upper[i]) for i in range(12)]))
    for mode in ('direct','known','unknown_positive'):
        for flag in (False,True):
            panel=[r for r in rows if r['mode']==mode and r['sensory']==flag]
            print(mode,flag,[r['possible'] for r in panel],sorted(set(i for r in panel for i in r['admitted'])),
                  max((v for r in panel for v in r['pre_first_bound'] if v is not None),default=None))
    (DEST/('sensory_impulse_bound.json' if relaxed else 'sensory_spacing_bound.json')).write_text(json.dumps(dict(targets=TARGETS,sources=SENSORY,cap=cap,rows=rows),indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--relaxed",action="store_true")
    main(parser.parse_args().relaxed)
