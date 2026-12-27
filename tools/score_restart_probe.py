"""Read only probes whose trajectories reproduce the original B gradient trials."""
from restart_probe import SOURCE,OUT,ORDERS,ARMS,np


def load(o,a):
    name=f'0-{o}-{a}--1.npz'
    with np.load(OUT/name) as z,np.load(SOURCE/name) as ref:
        x=z['trace']
        np.testing.assert_array_equal(x[:,:46],ref['trace'])
    assert x.shape==(20000,105) and np.isfinite(x).all()
    return x


if __name__=='__main__':
    for o in ORDERS:
        for a in ARMS:
            x=load(o,a)
            print(o,a)
            for j in (3,9,10,17,18,23,43):
                t=np.flatnonzero(x[:,54+j])
                print(j,len(t),t[:14])
            print('A6 drive',x[13000:17000,51].max(),'downstream',x[13000:17000,100:103].sum(0))


def compare(x,y):
    arrivals=np.flatnonzero(x[:,63])+570
    missing=[int(t) for t in arrivals if t+10<len(x) and not x[t:t+11,43].any()]
    if not missing:
        raise ValueError('no complete missing event')
    t=missing[0]
    same=np.array_equal(x[:t],y[:t])
    restored=np.flatnonzero(y[t:t+11,43])
    return dict(arrival=t,same_prefix=same,
                prior43=t-int(np.flatnonzero(x[:t,97])[-1]),
                latency=int(restored[0]) if same and restored.size else None,
                A5=np.flatnonzero(y[:,43]).tolist(),
                delta_y_um=float((y[-1,1:39:3]-x[-1,1:39:3]).mean()*1e6))


def cuts():
    for o in ORDERS:
        for a in ARMS:
            x=load(o,a)
            with np.load(OUT/'cut43'/f'0-{o}-{a}--1.npz') as z:
                y=z['trace']
            assert x.shape==y.shape and np.isfinite(y).all()
            print(o,a,compare(x,y))


def mirror(folder,o,a):
    def endpoint(k):
        with np.load(folder/f'0-{o}-{a}-{k}.npz') as z:
            x=z['trace']
        assert x.shape==(20000,46 if folder==SOURCE else 105) and np.isfinite(x).all()
        return float(x[-1,1:39:3].mean()*1e6)
    return endpoint(1)-endpoint(-1)


def contrasts():
    for o in ORDERS:
        for folder in (SOURCE,OUT/'cut43'):
            v={a:mirror(folder,o,a) for a in ARMS}
            print(o,folder.name,v,v['B+']-v['A+'],v['B+']-v['omit'])


if __name__=='__main__':
    cuts()
    contrasts()
