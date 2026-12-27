"""Validate offline receptor reconstruction against recorded pre-step sites."""
import json
import numpy as np
from audit_field_input import adaptation_drive, blocked
from tanh_extent import DEST, base


def verify(seed, sign):
    params = base.ROOT/f'data/local/research98/seed{seed}/body.params'
    width = float(params.read_text().split()[21])/1000
    with np.load(DEST/f'{seed}_{sign}.npz') as z:
        trace, actual = z['trace'], z['sensor_y_m']
    xy = trace[:-1,3:5]-trace[:-1,:2]
    yaw = np.unwrap(np.r_[0.,np.arctan2(xy[:,1],xy[:,0])])
    estimated = np.r_[0.,trace[:-1,1]][:,None]+np.cos(yaw)[:,None]*np.array([-width,width])
    np.testing.assert_allclose(estimated,actual,atol=1e-12,rtol=0)
    for g in (5000,500):
        for smooth in (True,False):
            def masks(y):
                u = sign*g*y
                c = .5+.5*np.tanh(2*u) if smooth else np.clip(.5+u,0,1)
                drive = adaptation_drive(c)
                return np.stack(((c==0)|(c==1), blocked(drive), drive*4.8>=1))
            np.testing.assert_array_equal(masks(estimated),masks(actual))
    return float(np.max(abs(estimated-actual)))


if __name__ == '__main__':
    results = {f'{s}_{k}':verify(s,k) for s in range(6) for k in (-1,1)}
    print(max(results.values()))
    (DEST/'surface_errors_m.json').write_text(json.dumps(results,indent=2))
