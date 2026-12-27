"""Descriptive fixed-axis displacement around the original reverse impulses."""
import json
import numpy as np
from score_reignition import DEST, load


def partition(x, y, mdn, endings):
    if len(mdn)!=2 or len(endings)!=2:
        return None
    bounds = np.array([12000,mdn[1],*endings,22000,37000])
    if not (np.diff(bounds)>0).all():
        return None
    def poses(trace):
        return trace[bounds-1,:39].reshape(-1,13,3)[:,:,:2]*1e6
    a,b = poses(x),poses(y)
    axis = a[0,0]-a[0,6]
    axis /= np.linalg.norm(axis)
    diff = np.diff((a-b).mean(axis=1),axis=0)@axis
    np.testing.assert_array_equal(a[:2],b[:2])
    return dict(bounds=bounds.tolist(),delta=diff.tolist())


if __name__=='__main__':
    out=[]
    for r in json.loads((DEST/'report.json').read_text())['rows']:
        s = r['seed']
        a,b = r['original'],r['cut']
        p = partition(load(s,'original')[0],load(s,'cut')[0],a['mdn'],a['endings'])
        if p is not None:
            np.testing.assert_allclose([sum(p['delta'][:4]),p['delta'][4]],
                                       [a['backup']-b['backup'],a['resume']-b['resume']],atol=1e-7,rtol=0)
            print(s,np.round(p['delta'],2))
        out.append(dict(seed=s,parts=p))
    (DEST/'motion.json').write_text(json.dumps(out,indent=2))
