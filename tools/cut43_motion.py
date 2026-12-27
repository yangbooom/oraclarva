"""Resolve archived seed-0 B centroid movement using the preceding posterior axis."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'


def components(path):
    with np.load(path) as z:
        p = z['trace'][:, :39].reshape(20000, 13, 3)[:, :, :2]*1e6
    c = p.mean(axis=1)
    axis = p[:-1,6] - p[:-1,12]
    axis /= np.linalg.norm(axis,axis=1)[:,None]
    step = np.diff(c,axis=0)
    along = (step*axis).sum(axis=1)
    fwd, rev = np.maximum(along,0), np.minimum(along,0)
    side = step-along[:,None]*axis
    y = np.array([fwd@axis[:,1],rev@axis[:,1],side[:,1].sum(),c[0,1]])
    np.testing.assert_allclose(y.sum(),c[-1,1],atol=1e-8)
    return y, np.array([fwd.sum(),-rev.sum(),np.linalg.norm(side,axis=1).sum()])


def main():
    for order in ('AB','BA'):
        change = {}
        for arm in ('B+','A+','omit'):
            vals=[]
            for folder in ('matched_movement98','restart_probe98/cut43'):
                pos,neg=[components(ROOT/folder/f'0-{order}-{arm}-{sign}.npz') for sign in (1,-1)]
                vals.append((pos[0]-neg[0],(pos[1]+neg[1])/2))
            delta = vals[1][0]-vals[0][0]
            change[arm]=delta
            print(order,arm,'mirror',*[round(y.sum(),2) for y,_ in vals], 'Δ',delta.round(2),'path Δ',(vals[1][1]-vals[0][1]).round(2))
        for arm in ('A+','omit'):
            d=change['B+']-change[arm]
            print(order,'vs',arm,d.round(2),round(d.sum(),2))


if __name__=='__main__':
    main()
