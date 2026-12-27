"""A6 and A5 recruitment in the first archived A/AB/A+ Pre-goro3 pairs."""
from score_pregoro import trains
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
rows=[]
for s in range(6):
    for k in (-1,1):
        name=f'{s}-AB-A+-{k}.npz'
        with np.load(base/'matched_a98'/name) as a,np.load(base/'matched_odor_cross98/pair_cut'/('A-'+name)) as b:
            assert a['graph']==b['graph'] and a['channels']!=b['channels']
            pair=a['trace'],b['trace']
        row=[]
        for x in pair:
            a6,a5=[np.flatnonzero(x[:,i]).tolist() for i in (44,43)]
            waves=trains(x)
            row.append([len(a6),len(a5),len(waves)])
            if s==5: print("seed 5 A6 ticks",a6)
            print(s,k,len(a6),a6[0],a5,[w[0] for w in waves])
        rows.append(row)
r=np.array(rows)
print('total',r.sum(0),'less',(r[:,1]<r[:,0]).sum(0),'more',(r[:,1]>r[:,0]).sum(0))
