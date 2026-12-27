"""Exploratory millisecond divergences, not evidence of a specific causal path."""
from mbe_restore import OUT, ORDERS, np, json


def timing(x):
    if x.shape!=(4000,2,9):
        raise ValueError('invalid paired replay')
    diff=x[:,0]!=x[:,1]
    out={}
    for name,cols in [('j1',[7,8]),('steer',[0,1]),('MDN',[2]),('forward',[3]),('PDM',[4]),('cast',[5,6])]:
        t=np.flatnonzero(diff[:,cols].any(1))
        out[name]=int(t[0]) if len(t) else None
        if len(t) and name!='j1':
            assert out['j1'] is not None and out['j1']<=out[name]
    return out


if __name__=='__main__':
    records={}
    for odor in ('blank','A','B'):
        panel={}
        for s in range(6):
            for o in ORDERS:
                for e in (0,1):
                    with np.load(OUT/f'{s}-{o}-{e}-{odor}.npz') as z:
                        panel[f'{s}-{o}-{e}']=timing(z['events'])
        records[odor]=panel
        print(odor,{k:[sum(r[k] is not None and r[k]<t for r in panel.values())
                       for t in (1000,3000,4000)] for k in next(iter(panel.values()))})
    (OUT/'timing.json').write_text(json.dumps(records,indent=2))
