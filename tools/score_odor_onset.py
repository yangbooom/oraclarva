"""Onset effects, with missing turns and opposite directions kept distinct."""
import json
from pathlib import Path
import numpy as np
from audit_first_heading import ROOT,classify
from audit_movement_exposure import concentrations,adaptation_drive
from hjk_mirror_prefix import first,timing

DEST=ROOT/'odor_onset98'


def compare(pair,width,*,short=False,slope=5000):
    rows=[]
    for k,x in zip((-1,1),pair,strict=True):
        if x.shape!=(3000 if short else 20000,53) or not np.isfinite(x).all():
            raise ValueError('invalid trace')
        h=classify(x[:,:46],k,short_probe=short)
        c=concentrations(x,k,width,slope,short_probe=short)
        c[:1000]=.5
        d=adaptation_drive(c)
        sat=(d*48000*.0001>=1).any(1)
        h.update(saturated_ms=int(sat.sum()),initial_saturation_ms=first(~sat[1000:]),
                 initial_drive=d[1000].tolist())
        rows.append(h)
    a,b=pair
    np.testing.assert_array_equal(a[:1000],b[:1000])
    diff=a!=b
    dn=first(diff[:,46:51].any(1))
    xyz=first(diff[:,:39].any(1))
    turn=min((r['ms5']-1 for r in rows if r['ms5'] is not None),default=None)
    direction=tuple(r['first5'] for r in rows)
    outcome=('missing' if 0 in direction else 'same_physical' if sum(direction)==0
             else 'both_high' if direction[0]==1 else 'both_low')
    return dict(trials=rows,dn=dn,xyz=xyz,turn=turn,outcome=outcome,
                dn_timing=timing(dn,turn),xyz_timing=timing(xyz,turn))


def analyze(*,short=False,weak=False):
    if weak and not short:
        raise ValueError("weak probe is only 3 s")
    folder=ROOT/"weak_onset98" if weak else DEST
    rows=[]
    for s in range(6):
        body=Path(__file__).resolve().parents[1]/f'data/local/research98/seed{s}/body.params'
        width=float(body.read_text().split()[21])/1000
        for slot in (1,2):
            for g in ('A+','B+'):
                pair=[]
                for k in (-1,1):
                    with np.load(folder/f'{s}-{slot}-{g}-{k}.npz') as z:
                        slope=150./48000./width if weak else 5000
                        if weak:
                            assert float(z['slope'])==slope
                        else:
                            assert int(z['onset'])==1000
                        pair.append(z['trace'][:3000 if short else 20000])
                rows.append(dict(seed=s,slot=slot,group=g,**compare(pair,width,short=short,slope=slope)))
    return rows


if __name__=='__main__':
    from collections import Counter
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--short',action='store_true')
    parser.add_argument('--weak',action='store_true')
    args=parser.parse_args()
    rows=analyze(short=args.short,weak=args.weak)
    folder=ROOT/"weak_onset98" if args.weak else DEST
    print('position divergence',sum(r['xyz'] is not None for r in rows))
    print('saturated ms',sum(t['saturated_ms'] for r in rows for t in r['trials']))
    for k in ('outcome','dn_timing','xyz_timing'):
        print(k,Counter(r[k] for r in rows))
    print('initial saturation ms',np.percentile([x['initial_saturation_ms'] for r in rows for x in r['trials']],[0,50,100]))
    (folder/('short.json' if args.short else 'timing.json')).write_text(json.dumps(rows,indent=2))
