"""Check both source streams until pre-step head exposure can first differ."""
from forward_cross import DEST,OUT,SOURCE,np,ORDERS
from matched_replay import DEST as HISTORY,GROUPS
from indexed_kinematics import components


def read(o,a,b,k):
    name=f'0-{o}-{a}-{k}.npz'
    with np.load(SOURCE/name) as z:
        base=z['trace']
    if a==b and (o,k)!=('AB',-1):
        return base
    with np.load(DEST/f'{o}-{a}-{b}-{k}.npz') as z:
        x=z['trace']
    assert x.shape==(20000,106) and np.isfinite(x).all()
    if a==b:
        with np.load(OUT/name) as z:
            np.testing.assert_array_equal(x[:,:105],z['trace'])
        np.testing.assert_array_equal(x[:,101],x[:,105])
        np.testing.assert_array_equal(x[:,:46],base)
    change=np.flatnonzero((x[:,:39]!=base[:,:39]).any(1))
    n=int(change[0])+1 if change.size else len(x)
    with np.load(HISTORY/name) as z:
        e=z['events'][:n]
    expected=e[:,GROUPS.index(a),:7].copy()
    np.testing.assert_array_equal(x[:n,105],expected[:,3])
    expected[:,3]=e[:,GROUPS.index(b),3]
    np.testing.assert_array_equal(x[:n,98:105],expected)
    return x[:,:46]


def report(x):
    starts=np.flatnonzero(x[13000:16000,44])+13000
    if not starts.size:
        return None
    t=int(starts[0])
    seq=[t]
    for col in range(43,38,-1):
        later=np.flatnonzero(x[t+1:,col])
        if not later.size:
            break
        t+=int(later[0])+1
        seq.append(t)
    return seq


def split(v):
    r=v['B+','B+']-v['B+','omit']
    s=v['omit','B+']-v['omit','omit']
    total=v['B+','B+']-v['omit','omit']
    return dict(total=total,reverse_loss=r,forward_gain=s,interaction=r-s)


if __name__=='__main__':
    for o in ORDERS:
        v={}
        for a in GROUPS:
            for b in GROUPS:
                x,y=[read(o,a,b,k) for k in (-1,1)]
                v[a,b]=components(y)['center']-components(x)['center']
                print(o,a,b,report(x),round(v[a,b],3))
        print(split(v))


def timing(o):
    def pair(b):
        x,y=[read(o,'omit',b,k) for k in (-1,1)]
        delta=(y[:,1:39:3]-x[:,1:39:3]).mean(1)*1e6
        parts={n:components(y)[n]-components(x)[n] for n in ('forward','backward','lateral')}
        return delta,parts
    a,p=pair('B+')
    b,q=pair('omit')
    with np.load(DEST/f'{o}-omit-B+--1.npz') as z:
        x=z['trace']
    t=report(x)[0]
    events={i:(np.flatnonzero(x[t:,54+i])+t).tolist() for i in (5,6,13,14)}
    return events,[(i,float(a[i]-b[i])) for i in (4409,10000,t-1,19999)],{n:p[n]-q[n] for n in p}


if __name__=='__main__':
    for o in ORDERS:
        print(o,timing(o))
