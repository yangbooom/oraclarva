"""Validate A1 as a cycle marker using archived 1 ms data only."""
from collections import Counter
import numpy as np
from audit_turn_transfer import ROOT, arc_point, angle, wrap, head_sweeps
from score_pregoro import trains


def metrics(x):
    assert x.shape==(20000,46) and np.isin(x[:,39:],(0,1)).all()
    a = np.flatnonzero(x[:,39])
    paths = trains(x)
    by_end = {p[-1]:p for p in paths}
    assert len(by_end)==len(paths)
    xy = x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid = arc_point(xy,.5)
    bend = wrap(angle(xy[:,0]-mid)-angle(mid-xy[:,-1]))
    sw = head_sweeps(bend)
    t = None
    if len(sw)>=2:
        start,stop,_=sw[0]
        peak=start+int(np.argmax(abs(bend[start:stop])))
        if not x[peak+1:sw[1][0],45].any():
            t=sw[1][0]
    windows=[]
    for l,r in zip(a,a[1:]):
        valid = l in by_end and r in by_end
        ref = t is not None and l<=t<r
        windows.append((r-l,valid,ref,by_end[r][0]-l if valid else -1))
    return a,paths,windows,t


def summary(items):
    counts=Counter(len(a) for a,_,_,_ in items)
    a1=sum(len(a) for a,_,_,_ in items)
    paths=[p for _,ps,_,_ in items for p in ps]
    phase=[]
    for a,ps,_,t in items:
        beginnings={p[-1]:p[0] for p in ps}
        for l,r in zip(a,a[1:]):
            if t is not None and l<=t<r and l in beginnings and r in beginnings:
                phase.append(((t-l)/(r-l),beginnings[r]-t))
    if phase:
        print("resweep phase, next A5 minus onset ms",np.percentile(phase,[0,25,50,75,100],axis=0))
    w=np.array([w for _,_,ws,_ in items for w in ws],dtype=int)
    print("n, A1 frequency, A1, trains, train dt",len(items),counts,a1,len(paths),
          np.percentile(np.diff(paths,axis=1),[0,50,100]))
    print("resweep eligible",sum(t is not None for *_,t in items))
    for name,group in (("all",w),("resweep",w[w[:,2]==1])):
        if not len(group):
            continue
        v=group[:,0]
        print(name,len(v),"ordered",group[:,1].sum(),"ms",np.percentile(v,[0,25,50,75,100]),
              "over6120",(v>6120).sum(),"A5 before prior A1",((group[:,1]>0)&(group[:,3]<0)).sum())
        good=group[group[:,1]==1]
        if len(good):
            print("A5 phase",np.percentile(good[:,3]/good[:,0],[0,25,50,75,100]))


if __name__=="__main__":
    all_items=[]
    for name in ("matched_a98","matched_movement98"):
        items=[]
        for s in range(6):
            for o in ("AB","BA"):
                for arm in ("A+","B+","omit"):
                    for k in (-1,1):
                        with np.load(ROOT/name/f"{s}-{o}-{arm}-{k}.npz") as z:
                            items.append(metrics(z["trace"]))
        summary(items)
        all_items.extend(items)
    summary(all_items)
