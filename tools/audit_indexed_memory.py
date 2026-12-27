"""Rebuild all paired scores from the saved trajectories without choosing an endpoint."""
import json
import numpy as np
from indexed_memory_panel import DEST, base, check


def timing(a,b):
    def first(mask):
        t = np.flatnonzero(mask)
        return int(t[0]) if len(t) else None
    if a.shape != (20000,46) or b.shape != a.shape:
        raise ValueError('expected full 20 s panel')
    delta = a!=b
    return dict(position=first(delta[:,:39].any(1)),wave=first(delta[:,39:45].any(1)),
                cast=first(delta[:,45]))


def read(seed,kind):
    check(seed,kind)
    folder = DEST/'intact'/kind
    meta = json.loads((folder/f'{seed}.json').read_text())
    values = {}
    times = {}
    for odor in ('A','B'):
        for sign in (-1,1):
            pair = []
            for group in ('A+','B+'):
                with np.load(folder/f'seed{seed}'/f'{group}{odor}_{sign}.npz') as saved:
                    x = saved['trace']
                if not np.isfinite(x).all() or not np.isin(x[:,39:],(0.,1.)).all():
                    raise ValueError('invalid state')
                pair.append(x)
                row, = [r for r in meta['trials'] if (r['group'],r['odor'],r['sign'])==(group,odor,sign)]
                values[group,odor,sign] = [base.displacement_y_um(x[:t]) for t in range(1000,20001,1000)]
                if values[group,odor,sign][-1]!=row['displacement_y_um']:
                    raise ValueError('endpoint drift')
            times[f'{odor}:{sign}'] = timing(*pair)
            if kind=='learning_off':
                np.testing.assert_array_equal(*pair)
    scores = [base.d.memory_score({k:v[t] for k,v in values.items()}) for t in range(20)]
    if scores[-1]!=meta['score']:
        raise ValueError('score drift')
    return dict(seed=seed,kind=kind,times=times,scores=scores,
                common_um=[(s['A']-s['B'])/2 for s in scores])


def report():
    panel = base.report('intact',DEST)
    rows = [read(s,k) for k in base.d.MEMORY_CONDITIONS for s in range(6)]
    summary = {}
    for k in base.d.MEMORY_CONDITIONS:
        subset = [r for r in rows if r['kind']==k]
        avg = {m:np.mean([[score[m] for score in r['scores']] for r in subset],axis=0).tolist()
               for m in ('A','B','reciprocal_um')}
        avg['common_larger'] = sum(abs(r['common_um'][-1])>abs(r['scores'][-1]['reciprocal_um'])
                                   for r in subset)
        avg['both_positive'] = sum(min(r['scores'][-1]['A'],r['scores'][-1]['B'])>0 for r in subset)
        avg['positions_differ'] = sum(t['position'] is not None for r in subset for t in r['times'].values())
        summary[k] = avg
    return dict(panel=panel,rows=rows,summary=summary)


if __name__=='__main__':
    result = report()
    (DEST/'audit.json').write_text(json.dumps(result,indent=2))
    print(result['panel'])
    for kind,summary in result['summary'].items():
        print(kind,{k:v[-1] if isinstance(v,list) else v for k,v in summary.items()})
