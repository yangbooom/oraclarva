"""Compare stored trajectories and readouts. No neural, random or body replay."""
from pathlib import Path
import json
import numpy as np
from audit_movement_exposure import concentrations

root = Path(__file__).resolve().parents[1] / 'data/local'
runs = root/'l1em_public_connectome/runs/control/mujoco_v1'


def first(a):
    z = np.flatnonzero(a)
    return int(z[0]) if z.size else None


def audit():
    for seed in range(6):
        width = float((root/f'research98/seed{seed}/body.params').read_text().split()[21])/1000
        for row in json.loads((runs/f'relay_movement98/{seed}.json').read_text()):
            l,g,k = row['slot'],row['group'],row['sign']
            tag = f'{seed}-{l}-{g}-{k}'
            source = 'indexed_memory98' if l == 1 else 'indexed_second98'
            with np.load(runs/f'{source}/intact/paired/seed{seed}/{g}B_{k}.npz') as f:
                c = concentrations(f['trace'],k,width)
            with np.load(runs/f'relay_movement98/{tag}.npz') as f:
                d = concentrations(f['trace'],k,width)
            with np.load(runs/f'relay_feedback98/{tag}.npz') as f:
                delta = f['original_path'][:,:,:5] != f['cut_path'][:,:,:5]
            diff = np.abs(c-d).max(axis=1)
            i = first(diff > 0)
            y = [first(a.any(axis=1)) for a in delta.transpose(1,0,2)]
            assert all(t is None or i is not None and t > i for t in y)
            yield dict(tag=tag, first=i, first_delta=None if i is None else float(diff[i]),
                       peak=float(diff.max()), first_output=y,
                       peak_before=[None if t is None else float(diff[:t].max()) for t in y])


if __name__ == '__main__':
    rows = list(audit())
    assert len(rows)==48
    for row in rows:
        print(json.dumps(row))
    for k in ['first_delta','peak','peak_before']:
        v = np.array([r[k] for r in rows],dtype=float).ravel()
        v = v[np.isfinite(v)]
        print(k,len(v),np.percentile(v,[0,50,100]),[(e,int((v<=e).sum())) for e in (0,1e-12,1e-8,1e-5,1e-3)])
