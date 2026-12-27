"""Directional association diagnostic. Keep all four conditions per seed together."""
import json
from itertools import permutations
import numpy as np


def unit(x):
    x=x-x.mean(axis=0)
    norm=np.linalg.norm(x,axis=0)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def compare(events,travel):
    if events.shape!=(6,2,2,3) or travel.shape!=(2,6,2):
        raise ValueError("missing conditions")
    if not (np.isfinite(events).all() and np.isfinite(travel).all()):
        raise ValueError("nonfinite contrast")
    x=unit(events*np.array([1,-1,1]))
    y=unit(travel.transpose(1,0,2))
    perm=np.array(list(permutations(range(6))))
    score=np.einsum('psabk,sab->pk',x[perm],y)/4
    return score[0],(score.max(1)[:,None]>=score[0]).sum(0)


if __name__=='__main__':
    from balanced_motion import DEST
    report=json.loads((DEST/'motion_gap'/'comparison.json').read_text())
    with np.load(DEST/'gap_score.npz') as z:
        print(compare(z['full'][...,:3],np.array(report['center']['adjusted']['seed'])))
