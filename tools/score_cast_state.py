"""Only score ticks with exactly equal bilateral concentrations."""
from cast_state import OUT,START,GROUPS,ORDERS,np


def score(x):
    assert x.shape==(4,20000-START,10) and np.isfinite(x).all()
    a=x[:,:16473-START]
    for i in (0,1):
        np.testing.assert_array_equal(a[i,:,5:7],a[i+2,:,5:7])
        np.testing.assert_array_equal(a[i,:,9],a[i+2,:,9])
    ticks=np.flatnonzero(a[1,:,9])
    pdm=np.flatnonzero(a[0,:,2]!=a[3,:,2])
    events=[[list(map(int,np.flatnonzero(y[:,j])+START)) for j in (3,4)] for y in a]
    return dict(events=events,stimulus_count=int(a[1,:,9].sum()),
                last_stim=int(ticks[-1])+START if ticks.size else None,
                last_pdm=int(pdm[-1])+START if pdm.size else None,
                gate_difference=float(abs(a[:,-1,7]-a[:,-1,8]).max()))


if __name__=='__main__':
    for o in ORDERS:
        for g in GROUPS:
            with np.load(OUT/f'{o}-{g}.npz') as z:
                print(o,g,score(z['trace']))
