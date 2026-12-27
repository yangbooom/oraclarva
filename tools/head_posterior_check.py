"""First-head-direction projections in stored physical coordinates only."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'


def measure(x):
    assert x.shape==(20000,46) and np.isfinite(x).all()
    ticks=np.flatnonzero(x[:,45])
    angle=np.degrees(np.arctan2(x[:,1]-x[:,4],x[:,3]-x[:,0]))
    hit=np.flatnonzero(np.abs(angle)>=5)
    assert bool(len(ticks))==bool(len(hit))
    if not len(hit):
        return
    t=ticks[0]
    u=hit[0]
    assert 0<t<=u
    side=np.sign(angle[u])
    y=x[:,1:39:3]*1e6*side
    def projected(i,j):
        if j>=len(y):
            return [np.nan]*4
        d=y[j]-y[i]
        return [d[0], d[9:13].mean(),d[12],d.mean()]
    return [t,u,side,not any(t<q<t+1000 for q in ticks),
            *projected(t-1,t+999),*projected(u,u+1000),*projected(t-1,t+1999),
            *projected(t-1,-1),*(projected(t+999,-1) if t+999<len(y) else [np.nan]*4)]


def report(tag,rows):
    a=np.array(rows)
    for j,name in enumerate(('cast1','angle1','cast2','end','after1')):
        v=a[:,4+4*j:8+4*j]
        v=v[np.isfinite(v).all(1)]
        if len(v):
            print(tag,name,len(v),'median',np.median(v,axis=0).round(2),'pos',(v>0).sum(0),'ge1',(v>=1).sum(0),'le-1',(v<=-1).sum(0))


if __name__=='__main__':
    rows=[]
    for folder in ('matched_a98','matched_movement98'):
        for s in range(6):
            for order in ('AB','BA'):
                for arm in ('A+','B+','omit'):
                    for k in (-1,1):
                        with np.load(root/folder/f'{s}-{order}-{arm}-{k}.npz') as z:
                            v=measure(z['trace'])
                        if v:
                            rows.append((folder,s,arm,v))
    report('all',[v for f,s,g,v in rows])
    report('omit',[v for f,s,g,v in rows if g=='omit'])
    report('isolated',[v for f,s,g,v in rows if v[3]])
    for seed in range(6):
        a=np.array([v for f,s,g,v in rows if s==seed])
        if len(a):
            print(seed,len(a),np.nanmedian(a[:,4:8],axis=0).round(2),np.isfinite(a[:,4]).sum(),(a[:,5]>=1).sum(),(a[:,6]>=1).sum())
    for tag,a in [('all',np.array([v for f,s,g,v in rows])),('omit',np.array([v for f,s,g,v in rows if g=='omit']))]:
        for j in (5,6):
            initial=(a[:,4]>=1)&(a[:,j]>=1)
            print(tag,j,'hit,same at 2s,end,further',initial.sum(),(a[initial,j+8]>=1).sum(),
                  (a[initial,j+12]>=1).sum(),(a[initial,j+16]>=1).sum())
