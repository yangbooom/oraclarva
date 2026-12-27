"""Partition tail progress by A5 cycles, holding prior sweep criteria fixed."""
import json
from collections import Counter
import numpy as np
from audit_bilateral import DEST, angle, arc_point, wrap, head_sweeps
from run_brain_crawl import interval_audit

KEYS=('forward','reverse','net','period','a6')


def progress(xy, node=12):
    axis=xy[:-1,6]-xy[:-1,12]
    norm=np.linalg.norm(axis,axis=1)
    if np.any(norm==0):
        raise ValueError('undefined axis')
    delta=np.diff(xy[:,node],axis=0)
    return np.r_[0.,np.einsum('ij,ij->i',axis,delta)/norm*1e6]


def measure(x):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    y=xy[::10]
    bend=wrap(angle(y[:,0]-arc_point(y,.25))-angle(arc_point(y,.5)-y[:,-1]))
    windows=[(10*a,10*b) for a,b,_ in head_sweeps(bend,start_deg=40)]
    spikes={f'A{i}':np.flatnonzero(x[:,38+i]).tolist() for i in range(1,7)}
    valid,rejected=interval_audit(spikes)
    if len(valid)+sum(rejected.values())!=max(0,len(spikes['A5'])-1):
        raise ValueError('cycle accounting failed')
    d=progress(xy)
    trunk=progress(xy,6)
    rows=[]
    for a,b in valid:
        if a==0:
            raise ValueError('pre-step pose unavailable')
        bounds=[a]+[next(t for t in spikes[f'A{i}'] if a<t<b) for i in (4,3,2,1)]+[b]
        overlap=any(lo<b and hi>a for lo,hi in windows)
        parts=[]
        for lo,hi in zip(bounds,bounds[1:]):
            p=d[lo:hi]
            parts.append(dict(forward=float(p[p>0].sum()),reverse=float(-p[p<0].sum()),
                              net=float(p.sum()),trunk=float(trunk[lo:hi].sum()),period=hi-lo,a6=int(x[lo:hi,44].sum())))
        sums={k:sum(p[k] for p in parts) for k in KEYS}
        if abs(sums['net']-sums['forward']+sums['reverse'])>1e-8:
            raise ValueError('progress mismatch')
        rows.append(dict(start=a,end=b,overlap=overlap,parts=parts,**sums))
    return dict(rows=rows,rejected=rejected,all_a6=len(spikes['A6']))


def decompose(sweep, clear, span, key="net"):
    """Symmetric time and pooled velocity terms, in micrometres."""
    def means(group):
        parts = [p for r in group for p in r['parts'][span]]
        time = sum(p['period'] for p in parts)
        return time / len(group), sum(p[key] for p in parts) / time

    ts, vs = means(sweep)
    tc, vc = means(clear)
    return (ts - tc) * (vs + vc) / 2, (vs - vc) * (ts + tc) / 2


def difference(rows):
    sweep=[r for r in rows if r['overlap']]
    clear=[r for r in rows if not r['overlap']]
    if not sweep or not clear:
        return None
    def delta(key):
        return float(np.mean([key(r) for r in sweep])-np.mean([key(r) for r in clear]))
    trunk = decompose(sweep, clear, slice(3, None), 'trunk')[1]
    relative = decompose(sweep, clear, slice(3, None))[1] - trunk
    return dict(motion=[trunk, relative], **{k:delta(lambda r:r[k]) for k in KEYS},
                early=decompose(sweep,clear,slice(0,3)),
                late=decompose(sweep,clear,slice(3,None)),
                phases=[delta(lambda r:r['parts'][i]['net']) for i in range(5)])


def report(records):
    diffs=[]
    for s in range(6):
        pair=[r['delta'] for r in records if r['seed']==s and r['delta'] is not None]
        if pair:
            row={k:np.mean([p[k] for p in pair],axis=0).tolist() for k in pair[0]}
            diffs.append(dict(seed=s,n=len(pair),**row))
    support={}
    for label,sign in [('advance',1),('recoil',-1)]:
        v=[sign*(-d['forward']-d['reverse']) for d in diffs]
        n=sum(d['net']<0 and a>0 for d,a in zip(diffs,v))
        support[label]=dict(n=n,passed=bool(n>=5 and np.mean(v)>0 and np.mean([d['net'] for d in diffs])<0))
    if diffs:
        late = [d['late'] for d in diffs]
        n = sum(rate < -abs(time) for time, rate in late)
        t, v = np.mean(late, axis=0)
        support['late_rate'] = dict(n=n, passed=bool(n >= 5 and v < -abs(t)))
        for i, label in enumerate(('trunk', 'relative')):
            values = np.array([d['motion'] for d in diffs])
            def dominates(pair):
                return bool(pair[i] < min(0, pair[1-i]))
            count = sum(map(dominates, values))
            support[label] = dict(n=count, passed=count >= 5 and dominates(values.mean(axis=0)))
        for d in diffs:
            if not np.isclose(sum(d['early']) + sum(d['late']), d['net'], atol=1e-8, rtol=0):
                raise ValueError('decomposition mismatch')
    return dict(diffs=diffs,support=support)


if __name__=='__main__':
    records=[]
    for s in range(6):
        for k in (-1,1):
            with np.load(DEST/f'{s}_{k}.npz') as z:
                obs=measure(z['trace'])
            records.append(dict(seed=s,sign=k,delta=difference(obs['rows']),**obs))
    stats=report(records)
    (DEST/'propulsion.json').write_text(json.dumps(dict(records=records,**stats),indent=2))
    rows=[r for rec in records for r in rec['rows']]
    print(len(rows),sum(r['overlap'] for r in rows),sum((Counter(x['rejected']) for x in records),Counter()))
    for n in range(3):
        v=[r['net'] for r in rows if min(2,r['a6'])==n]
        print(n,len(v),np.mean(v) if v else None)
    print(stats['support'])
    for k in ('net','forward','reverse','period','a6','phases','early','late','motion'):
        x=np.array([d[k] for d in stats['diffs']])
        print(k,x.round(2),x.mean(axis=0))
