"""Measure incremental shortening during the first reverse wave."""
import json
import numpy as np
from score_touch_phase import ROOT, REF, DEST


def metrics(trace, events, start, rest):
    points=trace[:,:39].reshape(-1,13,3)
    lengths=np.linalg.norm(np.diff(points[:,4:11],axis=1),axis=2)/rest
    onset=[]
    for j in range(6):
        times=np.flatnonzero(events[start:,25+j])+start
        if len(times)<1 or times[0]+2000>len(trace) or (len(times)>1 and times[1]-times[0]<=2000):
            raise ValueError('missing or overlapping window')
        onset.append(int(times[0]))
    initial=lengths[np.array(onset)-1,np.arange(6)]
    lowest=np.array([lengths[t:t+2000,j].min() for j,t in enumerate(onset)])
    return dict(onset=onset,pre_min=lengths[start-1001:start-1].min(axis=0).tolist(),
                initial=initial.tolist(),shortening=(100*(initial-lowest)).tolist())


def audit():
    rows=json.loads((DEST/'report.json').read_text())['rows']
    for r in rows:
        s=r['seed']
        cfg=(ROOT/f'data/local/research98/seed{s}/axial.feedback').read_text().splitlines()
        rest=np.array(list(map(float,cfg[1].split())))
        for key,path,t in [('early',REF/f'{s}_original.npz',12000),('late',DEST/f'{s}.npz',14500)]:
            with np.load(path) as z:
                r[key].update(metrics(z['trace'],z['events'],t,rest))
        sign=np.sign(r['early']['backup']-r['late']['backup'])
        r['delta']=(sign*(np.array(r['late']['shortening'])-r['early']['shortening'])).tolist()
    delta=np.array([r['delta'] for r in rows])
    print(delta.round(2),delta.mean(1),delta.mean())
    result=dict(rows=rows,support=bool((delta.mean(1)>0).sum()>=5 and delta.mean()>0))
    (DEST/'shortening.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    audit()
