"""Original seed-0 B traces, second A5 wave and fixed-window centroid motion."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1/matched_movement98'


def read(path):
    with np.load(path) as z:
        x=z['trace']
    assert x.shape==(20000,46) and np.isfinite(x).all()
    spikes={i:np.flatnonzero(x[:,38+i]) for i in range(1,7)}
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    c=p.mean(1)
    axis=p[:-1,6]-p[:-1,12]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    signed=(np.diff(c,axis=0)*axis).sum(1)
    def motion(a,b):
        return np.round([*(c[b]-c[a]),signed[a:b].sum(),p[b,12,1]-p[a,12,1]],2)
    restart=spikes[6][spikes[6]>=11000]
    info=None
    if len(spikes[5])>=2:
        a=restart[0]
        b=spikes[5][1]
        wave=[b]+[spikes[i][spikes[i]>b][0] for i in (4,3,2,1)]
        assert a<b and min(np.diff(wave))>0
        end=wave[-1]
        info=[int(a),int(b),int(end),int(b-a),int(end-b),motion(a,end)]
    print(path.stem,info,'13s',motion(13000,19999),'Y',round(c[-1,1],2))
    return c[-1,1]


if __name__=='__main__':
    for order in ('AB','BA'):
        for arm in ('B+','omit'):
            y=[read(ROOT/f'0-{order}-{arm}-{sign}.npz') for sign in (1,-1)]
            print('mirror',round(y[0]-y[1],2))
