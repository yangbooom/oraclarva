"""Audit pre-cast physical sampling in saved longitudinal trials only."""
import numpy as np
from pathlib import Path
from score_pregoro import trains

root = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1/matched_longitudinal98'


def measure(x,k):
    assert x.shape==(20000,53) and np.array_equal(x[:,45],x[:,51:].any(axis=1))
    cast=np.flatnonzero(x[:,45])
    t=int(cast[0]) if len(cast) else len(x)
    p=x[:t,:39].reshape(-1,13,3)*1e6
    yaw=np.arctan2(p[:,1,1]-p[:,0,1],p[:,1,0]-p[:,0,0])
    assert np.max(abs(yaw))<1e-9
    # X projections of bilateral samples coincide to this precision.
    dx=p[:,0,0]
    center=p.mean(axis=1)[:,0]
    tail=p[:,12,0]
    raw=.5+.005*k*dx
    sat=(raw<=0)|(raw>=1)
    hits=np.flatnonzero(sat)
    pre=trains(x[:t])
    n=min(len(p),1001)
    return dict(cast=bool(len(cast)),complete=bool(pre),a5=bool(x[:t,43].any()),
                clipped=bool(len(hits)),first_limit_forward=bool(len(hits) and dx[hits[0]]<0),
                prior_flat=bool(sat[-n:].all() and (np.ptp(np.clip(raw[-n:],0,1))==0)),
                net_head_forward=bool(dx[-1]<0),net_center_forward=bool(center[-1]<center[0]),
                net_tail_forward=bool(tail[-1]<tail[0]),
                head_down=bool(np.clip(raw[-1],0,1)<np.clip(raw[-n],0,1)),
                head_up=bool(np.clip(raw[-1],0,1)>np.clip(raw[-n],0,1)),
                full_second=t>=1001,head_um=dx[-1],center_um=center[0]-center[-1])


if __name__=='__main__':
    for k in (-1,1):
        rows=[]
        for seed in range(6):
            for order in ('AB','BA'):
                for arm in ('A+','B+','omit'):
                    with np.load(root/f'{seed}-{order}-{arm}-{k}.npz') as z:
                        assert z['gx'].item()==5000*k
                        rows.append(measure(z['trace'],k))
        for label,group in [('all',rows),('cast',[r for r in rows if r['cast']]),
                            ('run_candidate',[r for r in rows if r['cast'] and r['complete']])]:
            print(k,label,len(group),{a:sum(r[a] for r in group) for a in rows[0] if not a.endswith("_um")})
        early=[r for r in rows if r['cast'] and not r['a5']]
        for key in ('head_um','center_um'):
            print(k,key,len(early),np.percentile([r[key] for r in early],[0,50,100]))
