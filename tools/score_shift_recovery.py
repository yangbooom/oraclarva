"""Check donor sensory events and read recipient motor timing."""
from shift_recovery import OUT,MASKS,N,check,summarize,np,json


def read(s,m):
    with np.load(OUT/f'{s}-{m}.npz') as z:
        x=z['trace']
    assert x.shape==(N,98) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:,39:45],x[:,67:73])
    return x


def score():
    results=json.loads((OUT/'results.json').read_text())
    live={s:read(s,0) for s in (1,2)}
    for s,x in live.items():
        check(s,x)
        for j in range(4,12):
            print(s,j,np.flatnonzero(x[:,54+j])[np.flatnonzero(x[:,54+j])>=22000])
    for m in (0,*MASKS):
        for s in (1,2):
            x=read(s,m)
            for j in range(8):
                if m & (1<<j):
                    np.testing.assert_array_equal(x[:,58+j],live[3-s][:,58+j])
            r=summarize(x)
            assert results[f'{s}-{m}']==r
            print(s,m,r)


if __name__=='__main__':
    score()
