"""Seed 4, completed A panel. Time-normalized A5 phase and missing links."""
from pathlib import Path
import numpy as np
from collections import Counter
from score_pregoro import trains

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
for k in (-1,1):
    for cut in (False,True):
        hist=[]
        counts=[]
        shifts=[]
        missing=Counter()
        links=[]
        groups=[]
        for o in ('AB','BA'):
            for g in ('A+','B+','omit'):
                name=f'4-{o}-{g}-{k}.npz'
                f=root/'matched_odor_cross98/pair_cut'/('A-'+name) if cut else root/'matched_a98'/name
                with np.load(f) as z:
                    x=z['trace']
                events={i:np.flatnonzero(x[:,38+i]) for i in range(1,7)}
                a6,a5=events[6],events[5]
                counts.append([len(a6),len(a5),len(trains(x)),sum(a6<a5[0])])
                for lo,hi in zip(a5,a5[1:]):
                    u=a6[(a6>=lo)&(a6<hi)]
                    hist.append(np.histogram((u-lo)/(hi-lo),bins=np.linspace(0,1,5))[0])
                groups.append((bool(trains(x)),len(a6),np.array(hist[-2:]),events[1]-a5))
                for t in a5:
                    last=t
                    for target in (4,3,2,1):
                        dt=events[target]-last
                        valid=dt[(dt>=300)&(dt<=900)]
                        if not valid.size:
                            missing[(target,'censored' if last+900>=len(x) else 'outside')]+=1
                            if target==1:
                                shifts.append((int(last),int(dt[np.argmin(abs(dt))]),int(dt[dt>0][0]) if (dt>0).any() else None))
                            break
                        links.append((target,int(valid[0])))
                        last+=valid[0]
                print(k,cut,o,g,counts[-1],events[1].tolist(),a5.tolist(),np.array(hist[-(len(a5)-1):]).tolist())
        for ok in (False,True):
            group=[v for v in groups if v[0]==ok]
            if not group: continue
            bins=np.stack([v[2] for v in group]).sum(0)
            print('GROUP',k,cut,ok,len(group),sum(v[1] for v in group),bins.tolist(),[v[3].tolist() for v in group])
        h=np.array(hist)
        print('TOTAL',k,cut,np.sum(counts,0),missing,'quartiles',h.sum(0),'by cycle',h.reshape(6,-1,4).sum(0))
        print('miss',shifts)
        print('links',[(i,min(d for j,d in links if j==i),max(d for j,d in links if j==i)) for i in {j for j,d in links}])
