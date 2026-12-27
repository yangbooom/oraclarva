"""Matched donor versus self-generated odor histories. Descriptive, not causal."""
import json
import numpy as np
from gradient_transfer import compare
from score_balanced_dynamic import aligned,DEST


def main():
    report=json.loads((DEST/'motion_gap'/'comparison.json').read_text())
    travel=np.array(report['center']['adjusted']['seed'])
    with np.load(DEST/'dynamic_gap_own.npz') as a,np.load(DEST/'dynamic_gap.npz') as b,np.load(DEST/'dynamic.npz') as c:
        np.testing.assert_array_equal(a['panel'][...,:5,:],b['panel'][...,:5,:])
        for own in (False,True):
            diff=aligned(c['panel'],own)-aligned(a['panel'],own)
            v=diff[...,:3]*[1,-1,1]
            print('own',own,'mean',v.mean(0).round(2),'joint',(v>0).all((1,2)).sum(0))
            print('positive products',(v*travel.transpose(1,0,2)[...,None]>0).sum((0,1,2)))
            print(compare(diff[...,:3],travel))


if __name__=='__main__':
    main()
