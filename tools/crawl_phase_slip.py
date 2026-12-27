"""Track A3/A2 phase across rejected and accepted stored Step 98 intervals."""
from run_brain_crawl import ROOT,SEGS,interval_audit,np
base=ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98'
for s in range(6):
    with np.load(base/f'seed{s}.npz') as z:
        spikes={n:z['spikes_'+n] for n in SEGS}
        lengths=z['lengths_um'][:,5].astype(float)
    cycles,_=interval_audit(spikes)
    a6,a5,a4,a3,a2,a1=spikes.values()
    print('seed',s,'A5 long',(np.diff(a5)>9000).sum())
    for i,t in enumerate(a2):
        prev=a3[a3<t]
        if not prev.size or t-prev[-1]<=900:continue
        u=prev[-1]
        pair=next(((a,b) for a,b in cycles if a<t<b),None)
        missed=not (i and u>a2[i-1])
        def span(a,b):
            y=lengths[(a+9)//10:(b+9)//10]
            return [round(100*(1-y.min()/y.max()),3),round(y.max(),2)]
        print('A2',t,'lag',t-u,'period',t-a2[i-1],'stale',missed,'A5 start',a5[a5<t][-1],
              'A1 nearest',a1[np.argmin(abs(a1-t))]-t,
              'cycle',span(*pair) if pair else None,'A2-centered',span(t-2504,t+2504) if t+2504<=120000 else None)
    for i in np.flatnonzero(np.diff(a5)>9000):
        a,b=a5[i:i+2]
        print('gap',a,b,'events',*[x[(a<x)&(x<b)].tolist() for x in (a6,a4,a3,a2,a1)])
