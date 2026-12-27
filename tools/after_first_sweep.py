"""Matched high-first and low-first trajectories, with no-gradient control."""
import json
import numpy as np
from audit_first_heading import ROOT,classify

DEST=ROOT/'hjk_movement98'


def window(x,t,side):
    if side not in (-1,1) or t<0 or t+1000>=len(x):
        raise ValueError('incomplete window')
    y=x[t+1:t+1001]
    angle=side*np.degrees(np.arctan2(y[:,1]-y[:,4],y[:,3]-y[:,0]))
    if np.max(np.abs(np.diff(angle)))>=180:
        raise ValueError('angle wrap')
    travel=(y[-1,1:39:3]-x[t,1:39:3])*1e6*side
    return dict(head_um=float(travel[0]),tail_um=float(travel[-1]),center_um=float(travel.mean()),mean_deg=float(np.mean(angle)),end_deg=float(angle[-1]),
                n6_um=float(1e6*side*(y[-1,19]-x[t,19])),
                casts=int(y[:,45].sum()),reversal=bool((angle<=-5).any()))


def run():
    rows=[]
    for r in json.loads((DEST/'mirror_prefix.json').read_text()):
        if r['turn'] is None or r['turn']+1000>=20000:
            continue
        s,l,g,t=(r[k] for k in ('seed','slot','group','turn'))
        root=ROOT/('indexed_memory98' if l==1 else 'indexed_second98')
        traces={}
        for k in (-1,1):
            with np.load(root/f'intact/paired/seed{s}/{g}B_{k}.npz') as z:
                traces[k]=z['trace']
        with np.load(ROOT/f'uniform_order98/{s}_{l}_{g}.npz') as z:
            traces[0]=z['trace']
        np.testing.assert_array_equal(traces[1][:t+1,:39],traces[-1][:t+1,:39])
        side=classify(traces[1],1)['first5']
        assert side and all(classify(x,1)['ms5']==t+1 and classify(x,1)['first5']==side for x in traces.values())
        row=dict(seed=s,slot=l,group=g,driver=r['driver'],tick=t,side=side)
        for arm,k in [('high',side),('low',-side),('uniform',0)]:
            row[arm]=window(traces[k],t,side)
        rows.append(row)
    return rows


if __name__=='__main__':
    rows=run()
    print(len(rows))
    for k in rows[0]['high']:
        for arm in ('high','uniform','low'):
            x=np.array([r[arm][k] for r in rows])
            print(k,arm,x.mean())
        print('paired by seed',[round(float(np.mean([r['high'][k]-r['low'][k] for r in rows if r['seed']==s])),4)
                                for s in sorted({r['seed'] for r in rows})])
    (DEST/'after_sweep.json').write_text(json.dumps(rows,indent=2))
