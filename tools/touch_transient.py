"""Read transient crossings independently of the fixed endpoint decision."""
import json
import numpy as np
from touch_phase import REF, DEST


def transient(trace,start):
    xy = trace[start-1:start+10000,:39].reshape(10001,13,3)[:,:,:2]
    axis = xy[0,0]-xy[0,6]
    axis /= np.linalg.norm(axis)
    displacement = (xy-xy[0]).mean(axis=1)@axis*1e6
    below = np.flatnonzero(displacement < -20)
    return dict(first_ms=int(below[0]) if len(below) else None,
                min_ms=int(displacement.argmin()),min_um=float(displacement.min()),
                below_ms=len(below),endpoint=float(displacement[-1]))


if __name__=='__main__':
    rows=json.loads((DEST/'report.json').read_text())['rows']
    for r in rows:
        s=r['seed']
        for key,t,p in [('early',12000,REF/f'{s}_original.npz'),('late',14500,DEST/f'{s}.npz')]:
            with np.load(p) as z:
                values=transient(z['trace'],t)
            np.testing.assert_allclose(values['endpoint'],r[key]['backup'],atol=1e-7,rtol=0)
            r[key]['transient']=values
            print(s,key,values['first_ms'],values['min_ms'],round(values['min_um'],1),values['below_ms'])
    (DEST/'transient.json').write_text(json.dumps(rows,indent=2))
