"""Contrast full and sham touch with the gate intact and disconnected."""
import json
import numpy as np
from touch_gate import DEST, original
from touch_phase_divergence import compare
from check_native_touch import measure


def verdict(x):
    if x.shape!=(6,2,2) or not np.isfinite(x).all():
        raise ValueError('expected six paired contrasts')
    magnitude=abs(x[:,:,0]-x[:,:,1])
    delta=magnitude[:,1]-magnitude[:,0]
    return dict(mean=magnitude.mean(0).tolist(),delta=delta.tolist(),
                support=bool((delta<0).sum()>=5 and delta.mean()<0))


def summarize(x):
    observed=measure(x)
    a,b=observed['backup_um'],observed['resume_um']
    return dict(backup=a,resume=b,retreat=a < -20,success=a < -20 and b>20,
                casts=int(x[12000:22000,45].sum()),later=int(x[22000:37000,45].sum()))


def audit(seed):
    modes=('full','sham')
    traces=[original(seed,m) for m in modes]
    cut=[]
    for m in modes:
        with np.load(DEST/f'{seed}_{m}.npz') as z:
            cut.append(z['trace'])
    row=dict(seed=seed)
    for name,pair in [('intact',traces),('cut',cut)]:
        row[name]={m:summarize(x) for m,x in zip(modes,pair)}
        row[name]['divergence']=compare(*pair,12000)
    return row


if __name__=='__main__':
    rows=[audit(s) for s in range(6)]
    result={}
    for k in ('backup','retreat','success','casts','later'):
        x=np.array([[[r[c][m][k] for m in ('full','sham')] for c in ('intact','cut')] for r in rows])
        if k=='backup':
            result=verdict(x)
            print(result,x.round(2))
        else:
            print(k,x.sum(0))
    print([r['cut']['divergence'] for r in rows])
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,**result),indent=2))
