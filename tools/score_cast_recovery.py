"""Verify pre-step A1 gating against recorded bilateral activation."""
import json
from cast_recovery import OUT, ROOT, DEST, np, trains


def check_gate(x,settings):
    r0,gain,tension_gain,maximum,tau,_,adapt=settings
    bilateral=np.r_[0.,x[:-1,54:56].min(axis=1)]
    np.testing.assert_array_equal(x[:,57],np.minimum(1.,bilateral*tension_gain))
    rate=np.clip((x[:,56]-r0)*gain,0.,1.)
    raw=rate*x[:,57]*x[:,58]*maximum
    last=np.maximum.accumulate(np.where(x[:,60],np.arange(len(x)),-1))
    previous=np.r_[-1,last[:-1]]
    inhibition=np.where(previous<0,0.,maximum*adapt*np.exp(-(np.arange(len(x))-previous)*.001/tau))
    np.testing.assert_allclose(x[:,59],np.maximum(0.,raw-inhibition),rtol=0,atol=1e-20)


def score(s,cut):
    settings=(ROOT/f'data/local/research98/seed{s}/axial.feedback').read_text().splitlines()[-1]
    with np.load(OUT/f'{s}_{cut}.npz') as z:
        x=z['x']
    with np.load(DEST/'descending_lesion'/f'{s}.npz') as z:
        orig=z['trace']
    check_gate(x,list(map(float,settings.split())))
    np.testing.assert_array_equal(x[:,45:54],orig[:len(x),45:54])
    if not cut:
        np.testing.assert_array_equal(x[:,:54],orig[:len(x),:54])
        np.testing.assert_array_equal(x[:,60],orig[:len(x),54])
    else:
        assert len(x)==40000
    events=np.flatnonzero(x[:,60])
    row=dict(seed=s,cut=cut,ticks=len(x),recovery=events.tolist(),a6=int(x[:,44].sum()),
             trains=len(trains(x)),max_gate=float(x[:,57].max()),drive_ticks=int((x[:,59]>0).sum()))
    if events.size:
        t=int(events[0])
        row.update(bilateral=x[t-1,54:56].tolist(),rate=x[t,56],gate=x[t,57],
                   forward=x[t,58],current_nA=x[t,59]*1e9)
    return row


if __name__=='__main__':
    rows=[score(s,c) for c in (0,1) for s in range(6)]
    (OUT/'summary.json').write_text(json.dumps(rows,indent=2))
    for row in rows:
        print(row)
