"""Simultaneous reciprocal direction checks over all and leave-one-key-out means."""
from score_square_body import contrast
import numpy as np


def assess(panel):
    if panel.shape!=(2,6,2,2,2,3,6,3):
        raise ValueError('missing trials')
    c=contrast(panel.reshape(*panel.shape[:6],18)).reshape(2,6,2,2,6,3)
    x=np.stack([c[0],c[0]-c[1]])
    pooled=x.mean(-2,keepdims=True)
    estimates=np.concatenate([pooled,(x.sum(-2,keepdims=True)-x)/5],axis=-2)
    ok=(estimates>0).all(axis=(2,3))
    common=ok.all((0,2)).sum(0)
    passed=(common>=5)&(estimates.mean(1)>0).all((0,1,2,3))
    return pooled.squeeze(-2),ok,common,passed


if __name__=='__main__':
    from square_body import OUT
    with np.load(OUT/'keys.npz') as z:
        assert len(np.unique(z['events']))==12
        means,ok,common,passed=assess(z['values'])
    print('pooled',ok[:,:,0].sum(1),'common',common,'pass',passed)
    print('means',means.mean(1).round(3).tolist())
