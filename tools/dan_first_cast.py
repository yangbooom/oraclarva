"""Read matched pre-cast drive from archived direct-DAN onset trials."""
import json
import numpy as np
from scipy.signal import lfilter
from audit_first_heading import ROOT,classify

DEST=ROOT/'dan_i1_onset98'


def read(s):
    runs=[]
    for r in json.loads((DEST/f'{s}.json').read_text()):
        arm,k=r['arm'],r['sign']
        with np.load(DEST/f'{s}-{arm}-{k}.npz') as z:
            x=z['trace']
        assert x.shape==(20000,53) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
        h=classify(x[:,:46],k)
        assert h==r['heading']
        t=h['cast_tick']
        if t is not None:
            assert x[t,51]==1 and x[t,52]==0
        gate=lfilter([1],[1,-np.exp(-.002)],x[:,50])
        mv=lfilter([.04],[1,-.95],gate)
        runs.append((arm,k,x,h,gate,mv))
    assert len(set((a,k) for a,k,*_ in runs))==len(runs)==6
    return runs


def panel(s):
    runs=read(s)
    ts=sorted(set(h['cast_tick'] for _,_,_,h,_,_ in runs if h['cast_tick'] is not None))
    t0=ts[0]
    bounds=[]
    for t in ts:
        hits=[]
        below=[]
        for a,k,x,h,gate,mv in runs:
            c=h['cast_tick']
            if c is None or c>t:
                below.append(mv[t])
            elif c==t:
                hits.append(mv[t])
        if below:
            assert max(below)<min(hits)
        bounds.append([t,max(below) if below else None,min(hits)])
    rows=[]
    for a,k,x,h,gate,mv in runs:
        t=h['cast_tick']
        counts=x[t0-500:t0,46:51].sum(0).astype(int).tolist()
        row=dict(arm=a,sign=k,tick=t,head=h['ms5'],direction=h['first5']*k,counts=counts,
                 peak_before=float(gate[:t0+1].max()*8),pA=float(gate[t0]*8),mV=float(mv[t0]),
                 event_mV=None if t is None else float(mv[t]),end_um=k*h['y_um'])
        rows.append(row)
        print(s,a,k,t,h['ms5'],row['direction'],counts,*(round(row[j],4) for j in ['peak_before','pA','mV','end_um']))
    print(bounds)
    return dict(rows=rows,bounds=bounds)


if __name__=='__main__':
    result={s:panel(s) for s in (4,5)}
    (DEST/'first_drive.json').write_text(json.dumps(result,indent=2))
