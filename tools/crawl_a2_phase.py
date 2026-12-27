"""Read only Step 98 archive. Split A2 shortening by adjacent spikes and cast phase."""
import json
import numpy as np
from run_brain_crawl import ROOT, SEGS, interval_audit

base=ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98'
rows=[]
for r in json.loads(base.with_suffix('.json').read_text())['runs']:
    s=r['seed']
    with np.load(base/f'seed{s}.npz') as z:
        events={n:z['spikes_'+n] for n in SEGS}
        c=z['casts']
        length=z['lengths_um'][:,5].astype(float)
    cycles,bad=interval_audit(events)
    assert len(cycles)==r['all_cycles']['cycles'] and bad==r['rejection_reasons']
    for a,b in cycles:
        u,t,v=[e[(e>a)&(e<b)].item() for e in (events['A3'],events['A2'],events['A1'])]
        idx=np.arange((a+9)//10,(b+9)//10)
        y=length[idx]
        rows.append([s,a,t,100*(1-y.min()/y.max()),y.min(),y.max(),t-u,v-t,
                     sum((c>=a)&(c<b)),sum((c>=t-1000)&(c<t)),sum((c>=t)&(c<t+1000)),
                     idx[y.argmin()]*10-t,idx[y.argmax()]*10-t])
    w=np.array([row for row in rows if row[0]==s])
    true=r['all_cycles']['contraction_percent']['A2']
    print(s,'n A2 cast, samples, true, median',len(events['A2']),len(c),len(w),round(true,4),np.median(w[:,3:],0).round(3),sum(w[:,3]<41))
v=np.array(rows)
for s in [v[:,0]==1,v[:,0]!=1]:
    for i in [8,9,10]:
        for on in [True,False]:
            w=v[s&((v[:,i]>0)==on)]
            if len(w):print(s[0],i,on,len(w),int(sum(w[:,3]<41)),np.median(w[:,3:],0).round(2))
print(v[v[:,0]==1,1:].round(2))
print('post counts')
for s in range(6):
    w=v[v[:,0]==s]
    print(s,[(len(g),sum(g[:,3]<41),np.round(np.median(g[:,3:8],0),3).tolist() if len(g) else []) for g in [w[w[:,10]>0],w[w[:,10]==0]]])
for mask in (v[:,10]>0,(v[:,10]==0)&(v[:,9]>0),(v[:,10]==0)&(v[:,9]==0)):
    w=v[mask]
    print(len(w),sum(w[:,3]<41),np.round(np.median(w[:,3:8],0),3),np.round(np.percentile(w[:,3],[0,100]),3))
print('boundary',v[(v[:,3]>40)&(v[:,3]<42),:4])
for mask in [(v[:,0]==1)&(v[:,10]==0)&(v[:,3]<41),(v[:,0]==1)&(v[:,10]>0)]:
    w=v[mask]
    print('seed 1 A3-A2 and extremes',w[:,6],np.median(w[:,4:6],0))
assert len(v)==109
