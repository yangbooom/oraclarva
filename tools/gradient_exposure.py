"""Separate field geometry from the influence of the changed trajectory."""
import json
import numpy as np
from audit_long_exposure import ROOT, SOURCE
from audit_movement_exposure import concentrations


def audit():
    rows = []
    for s in range(6):
        params = ROOT.parents[3]/'research98'/f'seed{s}'/'body.params'
        width = float(params.read_text().split()[21])/1000
        for k in (-1, 1):
            for path, prefix in [(5000, ''), (500, 'weak_')]:
                with np.load(SOURCE/f'{prefix}{s}_{k}.npz') as z:
                    x = z['trace'][:20000, :46]
                for field in (5000, 500):
                    c = concentrations(x, k, width, slope=field)
                    boundary = ((c==0).all(1) | (c==1).all(1))
                    rows.append(dict(seed=s, sign=k, path=path, field=field,
                                     boundary_ms=int(boundary.sum()),
                                     disparity=float(abs(c[:,0]-c[:,1]).mean())))
    for path in (5000, 500):
        for field in (5000, 500):
            group = [r for r in rows if r['path']==path and r['field']==field]
            print(path, field, np.mean([r['boundary_ms'] for r in group]),
                  np.mean([r['disparity'] for r in group]))
    (SOURCE/'gradient_exposure.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    audit()
