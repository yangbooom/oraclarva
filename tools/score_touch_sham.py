"""Predeclared, paired Step 98 touch contrast with full precision endpoints."""
import json
import numpy as np
from touch_sham import DEST


def score(rows):
    if sorted(r['seed'] for r in rows) != list(range(6)):
        raise ValueError('need one trial per training seed')
    rows = sorted(rows,key=lambda r:r['seed'])
    values = np.array([[r[k] for k in ('pair','sham','deleted')] for r in rows])
    if values.shape!=(6,3,2) or not np.isfinite(values).all():
        raise ValueError('invalid displacement')
    backup = values[:,:,0] < -20
    recovery = backup & (values[:,:,1] > 20)
    delta = values[:,0,0]-values[:,1,0]
    return dict(backup=backup.sum(0).tolist(), recovery=recovery.sum(0).tolist(),
                changed=np.flatnonzero(backup[:,1]!=backup[:,2]).tolist(),
                delta=delta.tolist(), mean=float(delta.mean()),
                support=bool((delta<0).sum()>=5 and delta.mean()<0))


if __name__=='__main__':
    result=score(json.loads((DEST/'report.json').read_text()))
    print(result)
    (DEST/'scores.json').write_text(json.dumps(result,indent=2))
