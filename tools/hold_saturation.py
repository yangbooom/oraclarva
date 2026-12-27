"""Check the first fall below the excitation cap against individual A3 controls."""
from hold_force import TARGET,ix,layout,json,np


def first_decay(event,decay):
    if event<1 or not 0<decay<1 or not np.isfinite(event):
        raise ValueError('invalid excitation')
    n=int(np.floor(-np.log(event)/np.log(decay)))+1
    assert event*decay**n<1<=event*decay**(n-1)
    return n


def check(tag):
    src=ix.base.ROOT/f'data/local/research98/seed{tag[0]}'
    lines=(src/'muscles.map').read_text().splitlines()
    j,=[i for i,line in enumerate(lines) if line.startswith('348 ')]
    _,event,target=map(float,lines[j].split())
    params={int(l.split()[3]):list(map(float,l.split()[5:])) for l in lines[j+1:j+349]}
    ids=sum(layout(src)[1][:2],[])
    assert len(ids)==46
    with np.load(TARGET/f'detail_{tag}_0.npz') as z,np.load(TARGET/f'detail_{tag}_1.npz') as w:
        a,b=[v['trace'].reshape(20000,3,46) for v in (z,w)]
    times=[int(np.flatnonzero((a[:,i]!=b[:,i]).any(1))[0]) for i in range(3)]
    start,t,force=times
    assert t==force
    changed=np.flatnonzero(a[t,1]!=b[t,1])
    assert len(changed)==6
    np.testing.assert_array_equal(a[start:t,1:],b[start:t,1:])
    for i in changed:
        rise,fall,decay=params[ids[i]]
        n=first_decay(event,decay)
        last=int(b[t,0,i])
        assert last+n+1==t
        assert (b[start:t+1,0,i]==last).all()
        assert (a[start:t+1,0,i]>last).all()
        assert (np.arange(start,t+1)-a[start:t+1,0,i]-1<n).all()
        u=a[t-1,1,i]
        assert 0<u<target*event*decay**n<target
        factor=a[t,1,i]/(u+(target-u)*rise)
        expected=(u+(target*event*decay**n-u)*rise)*factor
        np.testing.assert_allclose(expected,b[t,1,i],rtol=0,atol=1e-14)
    return dict(times=times,actuators=[ids[i] for i in changed],last=last,steps=n,
                event=event,decay=decay,activation_before=float(u))


if __name__=='__main__':
    rows={k:check(k) for k in ('2-AB-B+--1','3-AB-B+-1')}
    print(rows)
    (TARGET/'saturation.json').write_text(json.dumps(rows,indent=2))
