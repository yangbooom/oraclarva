"""Frozen neural readout under identical estimated histories from learning-off bodies."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
from audit_movement_exposure import concentrations
from indexed_signal import FIRST, SECOND, GRAPHS, restore, base, learned, setup, summarize

DEST = FIRST.parent/'naive_path98'


def history(seed,odor,sign):
    root=FIRST/'intact/learning_off'
    with np.load(root/f'seed{seed}'/f'A+{odor}_{sign}.npz') as data:
        trace=data['trace']
    with np.load(root/f'seed{seed}'/f'B+{odor}_{sign}.npz') as data:
        np.testing.assert_array_equal(data['trace'],trace)
    width = float((base.ROOT/f'data/local/research98/seed{seed}/body.params').read_text().split()[21])/1000
    return concentrations(trace,sign,width)


def run(seed, *, record_dir=None):
    ref,ctx,labels=base.d.load_reference()
    p=ref['parameters']
    setup(ref['fit'],p)
    state=learned.cond._S
    groups=dict(app=state['mbon'][state['app_local']],av=state['mbon'][state['av_local']],
                forward=ctx.groups['dVNC_to_A8_A9'],MDN=ctx.groups['MDN'],**learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    paths={(o,s):history(seed,o,s) for o in 'AB' for s in (-1,1)}
    rows=[]
    for slot,root in enumerate((FIRST,SECOND),1):
        meta=json.loads((root/'intact/paired'/f'{seed}.json').read_text())
        for group in ('A+','B+'):
            graph=GRAPHS/f'{seed}-{slot}-{group}.olb'
            if {r['graph'] for r in meta['trials'] if r['group']==group}!={base.digest(graph)}:
                raise ValueError('wrong graph')
            net=restore(graph,ctx.network(seed),seed)
            for (odor,sign),path in [(('A',0),np.full((20000,2),.5)),*paths.items()]:
                loop=learned.nav.BrainLoop(ctx,seed,learned._C['steer'],p['orn_max_hz'],(),
                                            p['transducer_hz'],p['transducer_kw'])
                loop.brain=learned.BrainStepper(net,seed=seed,background_hz=ctx.background_hz,
                                                background_weight_mv=ctx.background_mv)
                loop.brain.enable_indexed_retrieval()
                ids=state['odor_'+odor.lower()]
                loop.left_orn,loop.right_orn=(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                if record_dir is not None:
                    sizes=np.array([len(v) for v in groups.values()])
                    indices=np.concatenate(list(groups.values()))
                    offsets=np.r_[0,np.cumsum(sizes)[:-1]]
                    totals=np.empty((len(path)+1,len(groups)),dtype=np.int64)
                    totals[0]=0
                peak=0.
                for t,(l,r) in enumerate(path):
                    loop.descending(t*.001,.001,SimpleNamespace(left_intensity=l,right_intensity=r))
                    if record_dir is not None:
                        totals[t+1]=np.add.reduceat(loop.brain.total_counts[indices],offsets)
                    peak=max(peak,*(abs(s.drive) for s in loop.transducers))
                hz={k:float(loop.brain.total_counts[v].mean()/20) for k,v in groups.items()}
                hz['valence']=hz['app']-hz['av']
                rows.append(dict(seed=seed,slot=slot,group=group,odor=odor,sign=sign,peak=peak,hz=hz))
                if record_dir is not None:
                    counts=np.diff(totals,axis=0)
                    np.testing.assert_array_equal(counts.sum(0)/sizes/20,[hz[k] for k in groups])
                    expected,=[x for x in json.loads((DEST/f'{seed}.json').read_text())
                               if (x['slot'],x['group'],x['odor'],x['sign'])==(slot,group,odor,sign)]
                    if rows[-1]!=expected:
                        raise ValueError('Replay differs from stored trial')
                    np.savez_compressed(record_dir/f'{seed}-{slot}-{group}-{odor}-{sign}.npz',
                                        counts=counts,names=list(groups),sizes=sizes,concentration=path)
            print(seed,slot,group,flush=True)
    if record_dir is not None:
        return
    (DEST/f'{seed}.json').write_text(json.dumps(rows))


def report():
    rows=[]
    for seed in range(6):
        raw=json.loads((DEST/f'{seed}.json').read_text())
        for slot in (1,2):
            for g in ('A+','B+'):
                r=[x for x in raw if (x['seed'],x['slot'],x['group'])==(seed,slot,g)]
                blank,=[x['hz'] for x in r if x['sign']==0]
                for o in 'AB':
                    pair=[x for x in r if x['sign'] and x['odor']==o]
                    if sorted(x['sign'] for x in pair)!=[-1,1]:
                        raise ValueError('missing field')
                    delta={k:sum(x['hz'][k] for x in pair)/2-blank[k] for k in blank}
                    rows.append(dict(seed=seed,slot=slot,group=g,odor=o,**delta))
    return summarize(rows,list(blank))


if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        raise ValueError('require PYTHONHASHSEED=0')
    if len(sys.argv)==2:
        run(int(sys.argv[1]))
    else:
        DEST.mkdir(exist_ok=True)
        def start(seed):
            if not (DEST/f'{seed}.json').exists():
                subprocess.run([sys.executable,__file__,str(seed)],check=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(start,range(6)))
        (DEST/'report.json').write_text(json.dumps(report(),indent=2))
