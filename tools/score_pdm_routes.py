"""Evaluate the isolated PDM branches, retaining censored periods separately."""
import json
import numpy as np
from pdm_routes import DEST
from count_post_sweep import angle, arc_point, wrap, head_sweeps
from run_brain_crawl import interval_audit


def gaps(times,n):
    excess=int(np.maximum(0,np.diff(times)-6120).sum())
    longest=int(np.diff([0,*times,n]).max())
    return excess,longest


def support(*metrics):
    values=np.stack(metrics)
    if values.shape[1:]!=(6,) or not np.isfinite(values).all():
        raise ValueError('six paired seeds required')
    n=int((values>0).all(0).sum())
    return dict(n=n,means=values.mean(1).tolist(),passed=bool(n>=5 and (values.mean(1)>0).all()))


def measure(x):
    spikes={f'A{i}':np.flatnonzero(x[:,38+i]).tolist() for i in range(1,7)}
    valid,_=interval_audit(spikes)
    excess,longest=gaps(spikes['A5'],len(x))
    xy=x[::10,:39].reshape(-1,13,3)[:,:,:2]
    bend=wrap(angle(xy[:,0]-arc_point(xy,.25))-angle(arc_point(xy,.5)-xy[:,-1]))
    sweeps=head_sweeps(bend,start_deg=40)
    return dict(cast=int(x[:,45].sum()),sweep=len(sweeps),max_deg=float(abs(bend).max()),
                sez=int(x[:,53].sum()),a5=len(spikes['A5']),cycles=len(valid),
                excess=excess,longest=longest)


def read(s):
    rows={}
    ref=None
    for arm in ('11','01','10','00'):
        with np.load(DEST/f'{s}_{arm}.npz') as z:
            x=z['x']
        if ref is None:
            ref=x[:,46:51].copy()
        np.testing.assert_array_equal(x[:,46:51],ref)
        rows[arm]=measure(x)
    return rows


if __name__=='__main__':
    rows=[read(s) for s in range(6)]
    def vals(arm,key):
        return np.array([r[arm][key] for r in rows])
    stats={}
    for k in ('0','1'):
        stats['gate_at_S'+k]=support(*(vals('1'+k,q)-vals('0'+k,q) for q in ('cast','sweep')))
        stats['sez_at_G'+k]=support(vals(k+'1','excess')-vals(k+'0','excess'))
    for arm in rows[0]:
        print(arm,{key:vals(arm,key).round(1).tolist() for key in rows[0][arm]})
    print(stats)
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,stats=stats),indent=2))
