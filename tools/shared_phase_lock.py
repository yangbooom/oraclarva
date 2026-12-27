"""Audit archived seed 0 anterior phase, posterior interruption and relocking."""
import json
import numpy as np
from audit_first_heading import ROOT


def report(folder):
    with np.load(ROOT/folder/'seed0.npz') as z:
        spikes={i:z[f'spikes_A{i}'].astype(int) for i in range(1,7)}
        lengths=z['lengths_um'][:,4:10].astype(float)
        casts=z['casts'].tolist()
    def next_spike(i,t):
        a=spikes[i][spikes[i]>t]
        return int(a[0]) if len(a) else None
    def trough(i,t):
        # First 1.5 s after the segment's own spike, 10 ms samples.
        a=(t+9)//10
        b=min(len(lengths),(t+1500)//10+1)
        return int((a+np.argmin(lengths[a:b,i-1]))*10)
    rows=[]
    for t in spikes[5]:
        times=[int(t)]
        for i in range(4,0,-1):
            if times[-1] is None:
                break
            times.append(next_spike(i,times[-1]))
        lat=[b-a for a,b in zip(times,times[1:]) if b is not None]
        mins=[trough(5-j,v) for j,v in enumerate(times) if v is not None and v+1500<=120000]
        rows.append(dict(times=times,latency=lat,minima=mins,
                         complete=len(lat)==4 and all(300<=v<=900 for v in lat)))
    for row in rows:
        t=row['times'][2]
        prev=spikes[2][spikes[2]<t]
        if not prev.size or t+500>=120000:
            continue
        # Approximate sensory origin using 570 ms conduction + 2 ms to spike.
        elapsed=t-int(prev[-1])+572
        row['sensor_age_estimate']=elapsed
        row['adaptation_fraction_estimate']=float(3.35*np.exp(-elapsed/4000))
        row['A3_shortening_um_500']=float(lengths[t//10,2]-lengths[t//10+50,2])
    for ok in (False,True):
        r=[v for v in rows if v['complete']==ok and v['times'][-1] is not None]
        print('complete',ok,'age / adaptation / shortening',
              [(min(v[key] for v in r),max(v[key] for v in r)) for key in
               ('sensor_age_estimate','adaptation_fraction_estimate','A3_shortening_um_500')])
    print(folder,'complete',sum(r['complete'] for r in rows),len(rows))
    for ok in (False,True):
        r=[v for v in rows if v['complete']==ok and len(v['minima'])==5]
        print(ok,len(r),np.median([v['latency'] for v in r],axis=0),
              np.median([np.diff(v['minima']) for v in r],axis=0))
    for v in rows:
        if 20000<=v['times'][0]<33000 or v['times'][0]>100000:
            print(v)
    print('A6 lengths',[(t,round(lengths[t//10,5],3)) for t in (26150,26160,26170,106280,106290)])
    return dict(rows=rows,casts=casts)


if __name__=='__main__':
    out={d:report(d) for d in ('crawl_v98','shared_crawl98')}
    assert out['crawl_v98']['casts']==out['shared_crawl98']['casts']
    (ROOT/'shared_crawl98/seed0_phase.json').write_text(json.dumps(out,indent=2))
