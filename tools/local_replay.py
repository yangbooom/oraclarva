"""Replay observed brain spikes into nested local L1 subnetworks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import json
import subprocess
import numpy as np
from uniform_events import context,DEST,ROOT
from map_thoracic_candidate import PAIRS,SOURCE

TARGETS=list(sum(PAIRS.values(),())+('5904833','5297998'))


def replay(exe,n,edges,ticks,steps=400000):
    header=f'{n} {len(edges)} {steps} {len(ticks)}\n'
    text=header+''.join(f'{a} {b} {w:.17g}\n' for a,b,w in edges)
    raw=subprocess.check_output([exe],input=text.encode()+np.asarray(ticks,dtype='<u4').tobytes())
    *events,last=raw.splitlines()
    peak=np.fromstring(last,sep=' ')
    if peak.shape!=(n,) or not np.isfinite(peak).all():
        raise ValueError('bad peak')
    return np.array([list(map(int,line.split())) for line in events],dtype=int).reshape(-1,2),peak


def build(exe):
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                    ROOT/'native/local_replay.cpp','-o',exe],check=True)


def main(sensitivity=False):
    ctx=context()
    brain=ctx.state['base'].index
    data=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in data['neurons']}
    assert set(brain)=={k for k,v in cells.items() if v['winding_2023']}
    contacts=[(e['pre'],e['post'],sum(e['contacts_by_confidence'])) for e in data['edges']
              if e['post'] not in brain]
    near={a for a,b,n in contacts if b in TARGETS and a not in brain}
    panels={'direct':TARGETS,'near':TARGETS+sorted(near-set(TARGETS)),
            'all':TARGETS+sorted(set(cells)-set(brain)-set(TARGETS))}
    assert [len(v) for v in panels.values()]==[12,139,1947]
    if sensitivity:
        panels={k:panels['all'] for k in ('positive','negative')}
    signs=[ctx.network(s).signs for s in range(6)]
    def run(job):
        s,mode=job
        ids=panels[mode]
        idx={k:j for j,k in enumerate(ids)}
        edges=[]
        for a,b,n in contacts:
            if b not in idx:
                continue
            if a in brain:
                i=brain[a]
                scale=signs[s][i]*ctx.scale[i]
            elif a in idx and mode!='direct':
                i=3066+idx[a]
                scale=cells[a]['fast_sign'] or {'positive':1,'negative':-1}.get(mode,0)
            else:
                continue
            if scale:
                edges.append((i,idx[b],n*scale*ctx.fit.W_BASE))
        ticks=np.load(DEST/f'brain_ticks_{s}.npy')
        events,peak=replay(exe,len(ids),edges,ticks)
        np.savez_compressed(DEST/f'local_{mode}_{s}.npz',events=events,peak=peak,ids=ids)
        counts=np.bincount(events[:,1],minlength=len(ids))
        row=dict(seed=s,mode=mode,edges=len(edges),active=int((counts>0).sum()),spikes=len(events),
                 candidates=counts[:12].tolist(),peak=peak[:12].tolist())
        print(s,mode,row['active'],len(events),counts[:12].sum(),round(peak[:12].max(),4),flush=True)
        return row
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'local'
        build(exe)
        with ThreadPoolExecutor(4) as pool:
            rows=list(pool.map(run,[(s,m) for m in panels for s in range(6)]))
    (DEST/('local_signs.json' if sensitivity else 'local_replay.json')).write_text(json.dumps(dict(targets=TARGETS,rows=rows),indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--sensitivity',action='store_true')
    main(parser.parse_args().sensitivity)
