"""Time-resolved PDM input to cast detectors on matched donor paths."""
import numpy as np
from scipy.signal import lfilter


def bins(x,app,av):
    t=x.reshape(40,500,55).sum(1,dtype=np.int64)
    m=t[:,7:]
    q=np.column_stack([m[:,app].mean(1)-m[:,av].mean(1),t[:,[4,3,2,0,1,5,6]]])
    return q,lfilter([1.],[1.,-np.exp(-.001/.5)],x[:,4])


def temporal(v):
    if v.shape!=(6,2,40,8) or not np.isfinite(v).all():
        raise ValueError('incomplete bins')
    c=v.mean(1)
    d=(v[:,0]-v[:,1])/2
    return dict(common=abs(c).sum((0,1)).tolist(),specific=abs(d).sum((0,1)).tolist(),
                integrated_common=abs(c.sum(1)).sum(0).tolist(),
                integrated_specific=abs(d.sum(1)).sum(0).tolist())


def report(w,g,events):
    # seed, order, group, odor, gradient, donor/blank, interval, metric
    if w.shape!=(6,2,2,2,2,3,40,8) or g.shape!=(6,2,2,2,2,3,20000):
        raise ValueError('incomplete timing panel')
    delta=w[:,:,0]-w[:,:,1]
    raw=delta[:,:,:,:,:2].mean((1,3,4))
    blank=delta[:,:,:,:,2].mean((1,3))
    net=raw-blank
    out=dict(raw=temporal(raw),net=temporal(net))
    d=g[:,:,0]-g[:,:,1]
    for mode in ('all','first','later'):
        v=np.full((6,2,2,2,2,2),np.nan)
        n=0
        for (s,i,j,k),t in events.items():
            ticks={'all':t,'first':t[:1],'later':t[1:]}[mode]
            if not len(ticks):
                continue
            if ticks.min()<1:
                raise ValueError('no pre-event gate')
            n+=len(ticks)
            a=d[s,i,:,j,k]-d[s,i,:,j,2]
            v[s,i,j,k]=np.stack([a[:,ticks-1].mean(1),a[:,ticks].mean(1)])
        valid=np.isfinite(v[...,0,0])
        seeds=[]
        for seed in range(6):
            if not valid[seed].any():
                continue
            orders=[v[seed,i][valid[seed,i]].mean(0) for i in range(2) if valid[seed,i].any()]
            if len(orders)!=2:
                raise ValueError('unbalanced event order')
            seeds.append(np.mean(orders,0)*[1,-1])
        z=np.stack(seeds)
        out[mode]=dict(events=n,histories=valid.sum((1,2,3)).tolist(),seed=z.tolist(),
                       mean=z.mean(0).tolist(),both=(z<0).all(-1).sum(0).tolist())
    return out


if __name__=='__main__':
    from threshold_paths import DEST,A,SOURCE,ORDERS,json
    events={}
    for s,i,j,k in np.ndindex(6,2,2,2):
        with np.load((A,SOURCE)[k]/f'{s}-{ORDERS[i]}-omit-{2*j-1}.npz') as z:
            events[s,i,j,k]=np.flatnonzero(z['trace'][:,45])
    ref=json.loads((DEST/'paths_report.json').read_text())
    results={}
    with np.load(DEST/'timing.npz') as z:
        windows,gates=z['windows'],z['gates']
    for h,label in enumerate(('8','6')):
        r=report(windows[h],gates[h],events)
        for arm,orig in [('raw','frozen'),('net','net')]:
            for field in ('common','specific'):
                np.testing.assert_allclose(r[arm]['integrated_'+field],ref[label][orig][field+'_abs'],atol=1e-9,rtol=0)
            print(label,arm,np.round(r[arm]['common'][:3],3),np.round(r[arm]['specific'][:3],3))
        for arm in ('all','first','later'):
            print(label,arm,r[arm]['events'],r[arm]['histories'],np.round(r[arm]['mean'],4),r[arm]['both'])
        results[label]=r
    (DEST/'timing.json').write_text(json.dumps(results,indent=2))
