"""Paired diagnostic on fixed touch-relative windows."""
import json
import numpy as np
from touch_phase import DEST, REF
from touch_sham import ROOT, measure


def endpoints(xyz, start):
    poses = xyz[np.array([start,start+10000,start+25000])-1,:,:2]
    poses = np.array([round(float(x)*1e6,9) for x in poses.flat]).reshape(poses.shape)
    axis = poses[0,0]-poses[0,6]
    axis /= np.linalg.norm(axis)
    backup,resume = map(float,np.diff(poses.mean(1),axis=0)@axis)
    return backup,resume


def describe(trace, events, start, rest):
    if len(trace)<start+25000 or len(events)!=len(trace) or not np.isfinite(trace).all():
        raise ValueError('invalid trajectory')
    xyz = trace[:,:39].reshape(-1,13,3)
    length = np.linalg.norm(xyz[start-102:start-1,9]-xyz[start-102:start-1,10],axis=1)
    pre = np.diff(length)/(.001*rest)
    backup,resume = endpoints(xyz,start)
    a5 = np.flatnonzero(events[:start,17])
    def after(i):
        return np.flatnonzero(events[start:start+25000,i]).tolist()
    recovery = after(11)
    segments = [after(i) for i in range(25,31)]
    trains = None
    if len(set(map(len,segments)))==1:
        lags = np.diff(np.array(segments),axis=0)
        if ((lags>=590)&(lags<=600)).all():
            trains = len(segments[0])
    return dict(pre_ms=int((pre>=2e-5).sum()), latency=recovery[0] if recovery else None,
                since_a5=start-int(a5[-1]) if len(a5) else None, trains=trains, mdn=after(2),
                backup=backup,resume=resume,retreat=backup < -20,success=backup < -20 and resume>20)


def contrast(a,b):
    if a['pre_ms']==b['pre_ms'] or None in (a['latency'],b['latency']):
        return None
    return (a['latency']-b['latency'])*(1 if a['pre_ms']>b['pre_ms'] else -1)


def pair(s):
    cfg = (ROOT/f'data/local/research98/seed{s}/axial.feedback').read_text().splitlines()
    rest = float(cfg[1].split()[5])
    assert list(map(float,cfg[4].split()[:2]))==[1e-5,1e5]
    with np.load(REF/f'{s}_original.npz') as z:
        a = describe(z['trace'],z['events'],12000,rest)
        ref = measure(z['trace'])
        assert a['backup']==ref['backup_um'] and a['resume']==ref['resume_um']
    with np.load(DEST/f'{s}.npz') as z:
        b = describe(z['trace'],z['events'],14500,rest)
    return dict(seed=s,early=a,late=b,delta=contrast(a,b))


if __name__=='__main__':
    rows = [pair(s) for s in range(6)]
    v = [r['delta'] for r in rows if r['delta'] is not None]
    verdict = None if any(r[k]['latency'] is None for r in rows for k in ('early','late')) else (
        sum(x<0 for x in v)>=5 and sum(v)<0)
    for r in rows:
        print(r['seed'],r['delta'],[(k, d['pre_ms'],d['latency'],d['since_a5'],d['trains'],
                round(d['backup'],2),round(d['resume'],2)) for k in ('early','late') for d in [r[k]]])
    print(verdict)
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,support=verdict),indent=2))
