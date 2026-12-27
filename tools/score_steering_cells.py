"""Score pre-cast lateral activity without treating correlation as connectivity."""
import json
import numpy as np
from steering_cells import DEST

PAIRS={'A03a3':('17736654','16520950'),'DALd':('16851577','16950443')}


def lead(counts,casts):
    diff=counts[:,0].astype(float)-counts[:,1]
    baseline=500*diff.mean()
    sides=[]
    for j in range(2):
        sides.append([(1-2*j)*(float(diff[t-500:t].sum())-baseline)
                      for t in np.flatnonzero(casts[:,j]) if t>=500])
    means=[np.mean(v) for v in sides if v]
    return dict(value=float(np.mean(means)) if means else None, sides=sides,
                spikes=counts.sum(0).tolist())


def score(s):
    with np.load(DEST/f'cells_{s}.npz') as z:
        ids=z['ids'].tolist()
        counts=z['counts']
    with np.load(DEST/f'{s}_11.npz') as z:
        casts=z['x'][:,51:53]
    result={}
    for name,(l,r) in PAIRS.items():
        i,j=ids.index(l),ids.index(r)
        if not i<46<=j:
            raise ValueError('wrong side')
        result[name]=lead(counts[:,[i,j]],casts)
    result['pool']=lead(counts.reshape(-1,2,46).sum(2),casts)
    return result


if __name__=='__main__':
    rows=[score(s) for s in range(6)]
    summary={}
    for name in rows[0]:
        values=[r[name]['value'] for r in rows]
        v=[x for x in values if x is not None]
        n=sum(x>0 for x in v)
        summary[name]=dict(values=values,mean=float(np.mean(v)) if v else None,
                           n=n,support=bool(n>=5 and np.mean(v)>0))
        print(name,summary[name],[r[name]['spikes'] for r in rows])
    (DEST/'cell_lead.json').write_text(json.dumps(dict(rows=rows,summary=summary),indent=2))
