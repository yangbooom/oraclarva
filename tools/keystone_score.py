"""Aggregate within circuit, retaining all order and conditioning combinations."""
import numpy as np


def score(keys,angles,times):
    if angles.shape!=(96,5000) or not np.isfinite(angles).all() or times.shape!=(96,):
        raise ValueError('invalid 5 second panel')
    active=np.abs(angles)>=30
    np.testing.assert_array_equal(times,np.where(active.any(1),active.argmax(1),-1))
    result=np.full((6,2,4,2),-1)
    for (s,i,g,a,h,arm),t in zip(keys,times):
        if a!=0 or h!=4 or not 1<=g<=4 or not 0<=s<6 or i not in (0,1) or arm not in (0,1):
            raise ValueError('unexpected trial')
        result[s,i,g-1,arm]=int(t>=0)
    if (result<0).any():
        raise ValueError('incomplete panel')
    return result.sum((1,2))


if __name__=='__main__':
    from balanced_dynamic import DEST
    for name in ('dynamic','dynamic_gap'):
        with np.load(DEST/(name+'_keystone_body.npz')) as z:
            print(name,score(z['keys'],z['angles'],z['times']).tolist())
